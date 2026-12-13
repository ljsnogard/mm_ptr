#![feature(allocator_ext)]

//! 控制块内嵌 Allocator 析构的回归测试。
//!
//! Regression tests for dropping the allocator embedded in a control block.
//!
//! `OwnedInner` / `SharedInner` 把分配器直接存放在控制块内部。归还控制块内存
//! 之后，原来内嵌的那份 `A` 必须已经被移动到栈上并完成析构；否则 `A` 自己
//! 持有的资源（例如引用计数、内部缓冲）会永久泄漏。
//!
//! `OwnedInner` / `SharedInner` keep the allocator inside the control block.
//! Once the control block memory is released, the embedded `A` must already
//! have been moved to the stack and dropped; otherwise whatever resources `A`
//! owns (reference counts, internal buffers, ...) leak forever.
//!
//! 这里的 `TrackedAlloc` 记录三件事：存活实例数、分配/归还的指针是否由同一个
//! 实例完成、以及分配与归还次数。泄漏或「用克隆实例归还原实例分配的内存」
//! 都会让测试失败。
//!
//! `TrackedAlloc` records the number of live instances, whether each block is
//! deallocated by the very instance that allocated it, and the number of
//! allocate/deallocate calls. A leak or a deallocation through a clone fails
//! the tests.

use core::alloc::AllocatorClone;
use std::{
    alloc::{AllocError, Allocator, Global, Layout},
    collections::HashMap,
    mem::MaybeUninit,
    ptr::NonNull,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use mm_ptr::{Owned, Shared};

/// 测试分配器的共享状态。
/// Shared state of the test allocator.
#[derive(Debug, Default)]
struct TrackedState {
    /// 当前存活的 `TrackedAlloc` 实例数。
    /// Number of live `TrackedAlloc` instances.
    live_: AtomicUsize,
    /// 下一个实例编号。
    /// Next instance id.
    next_id_: AtomicUsize,
    /// 已分配指针 -> 分配该块的实例编号。
    /// Allocated pointer -> id of the instance that allocated it.
    allocations_: Mutex<HashMap<usize, usize>>,
    /// 是否出现过「用其它实例归还」的情况。
    /// Whether a block was ever deallocated by another instance.
    mismatched_dealloc_: AtomicBool,
    /// 累计分配次数。
    /// Total number of allocate calls.
    allocations_count_: AtomicUsize,
    /// 归还次数。
    /// Number of deallocate calls.
    deallocations_: AtomicUsize,
}

/// 记录生命周期的测试分配器，实际内存委托给 `Global`。
/// A lifecycle-tracking test allocator that delegates actual memory to `Global`.
#[derive(Debug)]
struct TrackedAlloc {
    id_: usize,
    state_: Arc<TrackedState>,
}

impl TrackedAlloc {
    fn new_() -> (Self, Arc<TrackedState>) {
        let state = Arc::new(TrackedState::default());
        state.live_.store(1usize, Ordering::SeqCst);
        let id = state.next_id_.fetch_add(1usize, Ordering::SeqCst);
        (
            Self {
                id_: id,
                state_: state.clone(),
            },
            state,
        )
    }
}

impl Clone for TrackedAlloc {
    fn clone(&self) -> Self {
        self.state_.live_.fetch_add(1usize, Ordering::SeqCst);
        let id = self.state_.next_id_.fetch_add(1usize, Ordering::SeqCst);
        Self {
            id_: id,
            state_: self.state_.clone(),
        }
    }
}

impl Drop for TrackedAlloc {
    fn drop(&mut self) {
        self.state_.live_.fetch_sub(1usize, Ordering::SeqCst);
    }
}

// SAFETY: 实际内存完全委托给 `Global`，本实现只做生命周期计数与指针归属记录。
// SAFETY: all memory operations are delegated to `Global`; this impl only
// records lifecycle counters and allocation ownership.
unsafe impl Allocator for TrackedAlloc {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let p = Global.allocate(layout)?;
        self.state_
            .allocations_count_
            .fetch_add(1usize, Ordering::SeqCst);
        self.state_
            .allocations_
            .lock()
            .unwrap()
            .insert(p.as_ptr() as *mut u8 as usize, self.id_);
        Ok(p)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        self.state_
            .deallocations_
            .fetch_add(1usize, Ordering::SeqCst);
        let owner = self
            .state_
            .allocations_
            .lock()
            .unwrap()
            .remove(&(ptr.as_ptr() as usize));
        if owner != Some(self.id_) {
            self.state_
                .mismatched_dealloc_
                .store(true, Ordering::SeqCst);
        }
        // SAFETY: 调用方按 `allocate` 返回的同一指针与布局归还内存。
        // SAFETY: the caller returns the exact pointer/layout from `allocate`.
        unsafe { Global.deallocate(ptr, layout) }
    }
}

// SAFETY: `TrackedAlloc` 在克隆时共享同一个 `Arc` 状态，满足 `AllocatorClone`
// 对「克隆出的分配器可替代原实例使用」的要求。
// SAFETY: clones share the same `Arc` state, so a clone can stand in for the
// original as `AllocatorClone` requires.
unsafe impl AllocatorClone for TrackedAlloc {}

fn live_(state: &TrackedState) -> usize {
    state.live_.load(Ordering::SeqCst)
}

fn pending_allocations_(state: &TrackedState) -> usize {
    state.allocations_.lock().unwrap().len()
}

fn allocations_(state: &TrackedState) -> usize {
    state.allocations_count_.load(Ordering::SeqCst)
}

fn deallocations_(state: &TrackedState) -> usize {
    state.deallocations_.load(Ordering::SeqCst)
}

fn mismatched_(state: &TrackedState) -> bool {
    state.mismatched_dealloc_.load(Ordering::SeqCst)
}

/// 断言分配器实例全部析构、控制块全部归还、且没有用克隆实例归还。
/// Assert every allocator instance is dropped, every block is returned, and
/// no block was returned through a clone.
fn assert_settled_(state: &TrackedState) {
    assert_eq!(
        live_(state),
        0usize,
        "有 Allocator 实例未被析构 / allocator instance leaked"
    );
    assert_eq!(
        pending_allocations_(state),
        0usize,
        "有控制块未被归还 / control block was not freed",
    );
    assert_eq!(
        allocations_(state),
        deallocations_(state),
        "分配/归还次数不一致 / allocation and deallocation counts differ",
    );
    assert!(
        !mismatched_(state),
        "使用了非分配方的 Allocator 实例归还内存 / deallocated by a different allocator instance",
    );
}

/// 测试 `Owned` 析构时内嵌分配器会被析构。
/// - 手段：用 `TrackedAlloc` 构造 `Owned<u32, TrackedAlloc>`，令其离开作用域。
/// - 判断：控制块归还后存活分配器实例数为 0、分配与归还次数相等，且归还是由
///   分配方实例完成。
///
/// Test goal: dropping `Owned` drops the embedded allocator.
/// - Method: build an `Owned<u32, TrackedAlloc>` and let it go out of scope.
/// - Assertion: after the control block is returned, no allocator instance is
///   live, allocate/deallocate counts match, and the block was returned by the
///   allocating instance.
#[test]
fn owned_drop_should_drop_allocator_() {
    let (alloc, state) = TrackedAlloc::new_();
    {
        let owned: Owned<u32, TrackedAlloc> = Owned::new(7u32, alloc);
        assert_eq!(*owned, 7u32);
        assert_eq!(live_(&state), 1usize);
    }
    assert_settled_(&state);
}

/// 测试 `Owned::into_inner` 取走载荷后内嵌分配器会被析构。
/// - 手段：构造 `Owned<u32, TrackedAlloc>` 后调用 `into_inner`。
/// - 判断：载荷正确返回，且分配器实例与控制块都已回收。
///
/// Test goal: `Owned::into_inner` drops the embedded allocator after moving the
/// payload out.
/// - Method: build an `Owned<u32, TrackedAlloc>` and call `into_inner`.
/// - Assertion: the payload is returned and both the allocator instance and the
///   control block are reclaimed.
#[test]
fn owned_into_inner_should_drop_allocator_() {
    let (alloc, state) = TrackedAlloc::new_();
    let owned: Owned<u32, TrackedAlloc> = Owned::new(7u32, alloc);
    assert_eq!(owned.into_inner(), 7u32);
    assert_settled_(&state);
}

/// 测试 `Owned::into_raw_with_allocator` / `from_raw_in` 往返后分配器会被析构。
/// - 手段：取出 `(载荷指针, A)`，再用 `from_raw_in` 重建并析构。
/// - 判断：重建后载荷不变；往返结束控制块归还且分配器实例全部析构。
///
/// Test goal: the allocator survives an `into_raw_with_allocator` /
/// `from_raw_in` round-trip and is dropped afterwards.
/// - Method: take `(payload pointer, A)` out, rebuild with `from_raw_in`, drop.
/// - Assertion: the payload is unchanged; afterwards the control block is
///   returned and all allocator instances are dropped.
#[test]
fn owned_raw_with_allocator_roundtrip_should_drop_allocator_() {
    let (alloc, state) = TrackedAlloc::new_();
    let owned: Owned<u32, TrackedAlloc> = Owned::new(13u32, alloc);
    let (raw, alloc) = Owned::into_raw_with_allocator(owned);
    assert_eq!(
        live_(&state),
        1usize,
        "分配器已随 `from_raw_in` 需要的值移出"
    );
    // SAFETY: `raw`/`alloc` 来自同一个控制块的 `into_raw_with_allocator`。
    let owned = unsafe { Owned::<u32, TrackedAlloc>::from_raw_in(raw, alloc) };
    assert_eq!(*owned, 13u32);
    drop(owned);
    assert_settled_(&state);
}

/// 测试 `Shared` 最后一次强引用释放时内嵌分配器会被析构。
/// - 手段：用 `TrackedAlloc` 构造唯一的 `Shared<u32, TrackedAlloc>` 后析构。
/// - 判断：控制块归还后存活分配器实例数为 0，且归还是由分配方实例完成。
///
/// Test goal: releasing the last strong reference of `Shared` drops the
/// embedded allocator.
/// - Method: build the only `Shared<u32, TrackedAlloc>` and drop it.
/// - Assertion: no allocator instance is live after the control block is
///   returned, and the allocating instance performed the deallocation.
#[test]
fn shared_drop_should_drop_allocator_() {
    let (alloc, state) = TrackedAlloc::new_();
    {
        let shared: Shared<u32, TrackedAlloc> = Shared::new(7u32, alloc);
        assert_eq!(*shared, 7u32);
        assert_eq!(live_(&state), 1usize);
    }
    assert_settled_(&state);
}

/// 测试 `Shared::try_into_inner` 取走载荷后内嵌分配器会被析构。
/// - 手段：构造唯一 `Shared<u32, TrackedAlloc>` 后调用 `try_into_inner`。
/// - 判断：载荷正确返回，且控制块与分配器实例都已回收。
///
/// Test goal: `Shared::try_into_inner` drops the embedded allocator after
/// moving the payload out.
/// - Method: build the only `Shared<u32, TrackedAlloc>` and call
///   `try_into_inner`.
/// - Assertion: the payload is returned and both the control block and the
///   allocator instance are reclaimed.
#[test]
fn shared_try_into_inner_should_drop_allocator_() {
    let (alloc, state) = TrackedAlloc::new_();
    let shared: Shared<u32, TrackedAlloc> = Shared::new(7u32, alloc);
    let value = shared.try_into_inner().ok().unwrap();
    assert_eq!(value, 7u32);
    assert_settled_(&state);
}

/// 测试 `Shared` 先于 `Weak` 释放时，`SharedInner` 与 `WeakInner` 的分配器
/// 都会被析构。
/// - 手段：构造 `Shared` 并 `downgrade` 出 `Weak`，先析构 `Shared` 再析构
///   `Weak`（此顺序下 `WeakInner` 由最后一个 `Weak` 释放）。
/// - 判断：`Weak` 存活时 `WeakInner` 的分配器副本仍存活；全部析构后实例数为
///   0，两块控制块都由各自的分配方实例归还。
///
/// Test goal: when `Shared` is released before `Weak`, the allocators embedded
/// in both `SharedInner` and `WeakInner` are dropped.
/// - Method: create a `Shared` plus a downgraded `Weak`, drop `Shared` first and
///   then `Weak` (in this order the last `Weak` releases `WeakInner`).
/// - Assertion: the `WeakInner` allocator copy stays alive while `Weak` exists;
///   afterwards no instance is live and each control block was returned by its
///   own allocating instance.
#[test]
fn shared_and_weak_should_drop_allocators_() {
    let (alloc, state) = TrackedAlloc::new_();
    let shared: Shared<u32, TrackedAlloc> = Shared::new(7u32, alloc);
    let weak = Shared::downgrade(&shared);
    assert_eq!(live_(&state), 2usize, "SharedInner 与 WeakInner 各持一份 A");
    assert_eq!(Shared::weak_count(&shared), 1usize);
    assert_eq!(weak.weak_count(), 1usize);
    drop(shared);
    assert_eq!(live_(&state), 1usize, "WeakInner 的分配器应仍存活");
    drop(weak);
    assert_settled_(&state);
}

/// 测试 `Weak::allocator` 返回的引用与 `WeakInner` 的生命周期一致，且不阻止
/// 分配器析构。
/// - 手段：在 `Weak` 存活时读取 `allocator()` 并访问其状态，随后先析构
///   `Shared` 再析构 `Weak`。
/// - 判断：引用可正常读取；最终所有分配器实例与控制块均被回收。
///
/// Test goal: the reference returned by `Weak::allocator` lives as long as the
/// `WeakInner` and does not prevent the allocator from being dropped.
/// - Method: read `allocator()` and touch its state while the `Weak` is alive,
///   then drop `Shared` and `Weak` in that order.
/// - Assertion: the reference is readable and, at the end, all allocator
///   instances and control blocks are reclaimed.
#[test]
fn weak_allocator_reference_should_not_prevent_drop_() {
    let (alloc, state) = TrackedAlloc::new_();
    let shared: Shared<u32, TrackedAlloc> = Shared::new(7u32, alloc);
    let weak = Shared::downgrade(&shared);
    {
        let a = weak.allocator().unwrap();
        assert_eq!(
            a.state_.live_.load(Ordering::SeqCst),
            2usize,
            "WeakInner 的分配器引用应指向存活实例",
        );
    }
    drop(shared);
    drop(weak);
    assert_settled_(&state);
}

/// 测试 `Shared::into_raw_with_allocator` / `from_raw_in` 往返后分配器会被析构。
/// - 手段：取出 `(载荷指针, A)`，再用 `from_raw_in` 重建并析构。
/// - 判断：重建后载荷不变；往返结束控制块归还且分配器实例全部析构。
///
/// Test goal: the allocator survives a `Shared::into_raw_with_allocator` /
/// `from_raw_in` round-trip and is dropped afterwards.
/// - Method: take `(payload pointer, A)` out, rebuild with `from_raw_in`, drop.
/// - Assertion: the payload is unchanged; afterwards the control block is
///   returned and all allocator instances are dropped.
#[test]
fn shared_raw_with_allocator_roundtrip_should_drop_allocator_() {
    let (alloc, state) = TrackedAlloc::new_();
    let shared: Shared<u32, TrackedAlloc> = Shared::new(13u32, alloc);
    let (raw, alloc) = Shared::into_raw_with_allocator(shared);
    assert_eq!(
        live_(&state),
        1usize,
        "分配器已随 `from_raw_in` 需要的值移出"
    );
    // SAFETY: `raw`/`alloc` 来自同一个控制块的 `into_raw_with_allocator`。
    let shared = unsafe { Shared::<u32, TrackedAlloc>::from_raw_in(raw, alloc) };
    assert_eq!(*shared, 13u32);
    drop(shared);
    assert_settled_(&state);
}

/// 测试「最后一个 Weak 先于 Shared 释放」不再泄漏 WeakInner。
/// - 手段：构造 `Shared` 并 `downgrade` 出 `Weak`，先析构 `Weak`，再析构
///   `Shared`。
/// - 判断：`Weak` 析构后 `Shared` 仍存活，因此按设计 WeakInner 及其分配器
///   仍保留（live=2）；`Shared` 析构后全部回收（live=0，allocs==deallocs）。
///
/// Test goal: dropping the last `Weak` before `Shared` no longer leaks
/// `WeakInner`.
/// - Method: create a `Shared` plus a downgraded `Weak`, drop `Weak` first and
///   `Shared` afterwards.
/// - Assertion: while `Shared` is alive the `WeakInner` (and its allocator) is
///   intentionally retained (live=2); after `Shared` drops everything is
///   reclaimed (live=0, allocs==deallocs).
#[test]
fn weak_first_should_release_weak_inner_on_shared_drop_() {
    let (alloc, state) = TrackedAlloc::new_();
    let shared: Shared<u32, TrackedAlloc> = Shared::new(7u32, alloc);
    let weak = Shared::downgrade(&shared);
    assert_eq!(live_(&state), 2usize, "SharedInner 与 WeakInner 各持一份 A");
    drop(weak);
    assert_eq!(live_(&state), 2usize, "Shared 仍存活时按设计保留 WeakInner",);
    assert_eq!(Shared::weak_count(&shared), 0usize);
    drop(shared);
    assert_settled_(&state);
}

/// 测试「Shared 全部析构后仍有 Weak」时按设计保留 WeakInner。
/// - 手段：构造 `Shared` 与 `Weak`，先析构 `Shared`，再在 `Weak` 存活期间
///   读取 `weak_count`、`allocator`，并确认升级失败；最后析构 `Weak`。
/// - 判断：`Shared` 析构后 WeakInner 仍可安全访问（`weak_count()==1`、
///   `allocator().is_some()`、`try_upgrade().is_err()`）；`Weak` 析构后
///   WeakInner 及其分配器才被回收。
///
/// Test goal: when all `Shared` handles are gone but a `Weak` remains,
/// `WeakInner` is intentionally kept alive.
/// - Method: create a `Shared` and a `Weak`, drop `Shared` first, then read
///   `weak_count`/`allocator` and check that upgrade fails while `Weak` is
///   alive; finally drop `Weak`.
/// - Assertion: after `Shared` drops, `WeakInner` is still safely accessible
///   (`weak_count()==1`, `allocator().is_some()`, `try_upgrade().is_err()`);
///   only dropping `Weak` reclaims `WeakInner` and its allocator.
#[test]
fn weak_should_keep_weak_inner_alive_after_shared_gone_() {
    let (alloc, state) = TrackedAlloc::new_();
    let shared: Shared<u32, TrackedAlloc> = Shared::new(7u32, alloc);
    let weak = Shared::downgrade(&shared);
    drop(shared);
    assert_eq!(live_(&state), 1usize, "WeakInner 的分配器应仍存活");
    assert_eq!(weak.weak_count(), 1usize);
    assert!(weak.allocator().is_some());
    assert!(weak.try_upgrade().is_err());
    drop(weak);
    assert_settled_(&state);
}

/// 测试最后一个 Weak 析构后 `Shared::weak_count` 归零且唯一性恢复。
/// - 手段：构造 `Shared` 与 `Weak`，析构 `Weak` 后检查 `weak_count` 与
///   `is_unique`，并用 `get_mut` 取得可变引用。
/// - 判断：`weak_count()==0`、`is_unique()==true`、`get_mut` 成功；随后
///   `Shared` 析构时回收两块控制块。
///
/// Test goal: after the last `Weak` drops, `Shared::weak_count` reaches zero
/// and uniqueness is restored.
/// - Method: create a `Shared` and a `Weak`, drop `Weak`, then check
///   `weak_count`/`is_unique` and obtain a mutable reference via `get_mut`.
/// - Assertion: `weak_count()==0`, `is_unique()==true`, `get_mut` succeeds;
///   dropping `Shared` reclaims both control blocks.
#[test]
fn last_weak_drop_should_zero_weak_count_() {
    let (alloc, state) = TrackedAlloc::new_();
    let mut shared: Shared<u32, TrackedAlloc> = Shared::new(7u32, alloc);
    let weak = Shared::downgrade(&shared);
    drop(weak);
    assert_eq!(Shared::weak_count(&shared), 0usize);
    assert!(Shared::is_unique(&shared));
    *Shared::get_mut(&mut shared).unwrap() = 8u32;
    assert_eq!(*shared, 8u32);
    drop(shared);
    assert_settled_(&state);
}

/// 测试唯一强引用在仍有 Weak 时 `try_into_inner` 成功，WeakInner 按设计保留。
/// - 手段：构造 `Shared` 与 `Weak` 后调用 `try_into_inner` 取走载荷，再检查
///   Weak 的升级与计数，最后析构 Weak。
/// - 判断：载荷正确返回；SharedInner 已释放，但 WeakInner 仍存活（升级失败、
///   `strong_count()==0`）；Weak 析构后两块控制块与分配器全部回收。
///
/// Test goal: `try_into_inner` succeeds while a `Weak` still exists, and
/// `WeakInner` is intentionally retained.
/// - Method: create a `Shared` and a `Weak`, take the payload with
///   `try_into_inner`, then inspect the `Weak` and finally drop it.
/// - Assertion: the payload is returned; `SharedInner` is released while
///   `WeakInner` stays alive (upgrade fails, `strong_count()==0`); dropping the
///   `Weak` reclaims both blocks and their allocators.
#[test]
fn try_into_inner_with_weak_should_keep_weak_inner_() {
    let (alloc, state) = TrackedAlloc::new_();
    let shared: Shared<u32, TrackedAlloc> = Shared::new(7u32, alloc);
    let weak = Shared::downgrade(&shared);
    let value = shared.try_into_inner().ok().unwrap();
    assert_eq!(value, 7u32);
    assert!(weak.try_upgrade().is_err());
    assert_eq!(weak.strong_count(), 0usize);
    drop(weak);
    assert_settled_(&state);
}

/// 并发场景下 Shared/Weak 的释放不会重复释放或泄漏。
/// - 手段：多个线程分别 clone `Shared`、downgrade `Weak`，按不同顺序析构；
///   主线程随后析构原始 `Shared`。
/// - 判断：全部线程结束后无分配器实例存活、控制块分配/归还次数相等，且每次
///   归还是由分配该块的实例完成。
///
/// Test goal: concurrent Shared/Weak release never double-frees or leaks.
/// - Method: several threads clone the `Shared`, downgrade a `Weak`, and drop
///   them in different orders; the main thread later drops the original
///   `Shared`.
/// - Assertion: afterwards no allocator instance is live, allocation and
///   deallocation counts match, and each block was returned by its allocating
///   instance.
#[test]
#[cfg_attr(miri, ignore)]
fn concurrent_shared_weak_release_should_not_leak_() {
    const THREADS: usize = 8usize;
    const ROUNDS: usize = 16usize;

    for _ in 0..ROUNDS {
        let (alloc, state) = TrackedAlloc::new_();
        let shared: Shared<u32, TrackedAlloc> = Shared::new(7u32, alloc);
        std::thread::scope(|scope| {
            for i in 0..THREADS {
                let s = shared.clone();
                scope.spawn(move || {
                    let w = Shared::downgrade(&s);
                    let w2 = w.clone();
                    if i % 2usize == 0 {
                        drop(w);
                        drop(s);
                        drop(w2);
                    } else {
                        drop(s);
                        drop(w);
                        drop(w2);
                    }
                });
            }
        });
        drop(shared);
        assert_settled_(&state);
    }
}

/// 本身为零尺寸的测试分配器，用于验证 ZST 控制块不会触发分配/归还。
/// A zero-sized test allocator used to prove that ZST control blocks never
/// invoke allocate/deallocate.
static ZST_ALLOC_CALLS_: AtomicUsize = AtomicUsize::new(0);
static ZST_DEALLOC_CALLS_: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug, Clone, Copy)]
struct ZstAlloc;

// SAFETY: 实际内存委托给 `Global`；本类型只用于断言 ZST 路径不调用分配器。
// SAFETY: memory is delegated to `Global`; this type only asserts that ZST
// paths never call the allocator.
unsafe impl Allocator for ZstAlloc {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        ZST_ALLOC_CALLS_.fetch_add(1usize, Ordering::SeqCst);
        assert!(layout.size() > 0usize, "零尺寸控制块不应调用 allocate",);
        Global.allocate(layout)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        ZST_DEALLOC_CALLS_.fetch_add(1usize, Ordering::SeqCst);
        assert!(layout.size() > 0usize, "零尺寸控制块不应调用 deallocate",);
        unsafe { Global.deallocate(ptr, layout) }
    }
}

// SAFETY: `ZstAlloc` 是 Copy 的零尺寸分配器，克隆与原实例等价。
// SAFETY: `ZstAlloc` is a Copy zero-sized allocator; clones are equivalent.
unsafe impl AllocatorClone for ZstAlloc {}

/// 测试 ZST 控制块使用 dangling 指针、不实际分配。
/// - 手段：用零尺寸的 `ZstAlloc` 构造 `Owned<(), ZstAlloc>`、空切片/空未初始化
///   切片，并覆盖 `into_raw`/`from_raw`、`into_raw_with_allocator`/`from_raw_in`、
///   `into_inner`、`leak` 与 ZST trait object coercion；最后用非 ZST 载荷确认
///   分配器在需要时仍会正常调用。
/// - 判断：所有 ZST 路径结束后 `allocate`/`deallocate` 计数均为 0；非 ZST
///   路径各调用一次，且不 panic。
///
/// Test goal: ZST control blocks use a dangling pointer instead of allocating.
/// - Method: build `Owned<(), ZstAlloc>`, empty slice and empty uninit slice with
///   the zero-sized `ZstAlloc`, covering raw round-trips, `into_inner`, `leak`,
///   and ZST trait-object coercion; finally use a non-ZST payload to verify the
///   allocator is still called when needed.
/// - Assertion: after all ZST paths both counters are zero; the non-ZST path
///   performs one allocation and one deallocation without panicking.
#[test]
fn owned_zst_should_use_dangling_without_allocating_() {
    ZST_ALLOC_CALLS_.store(0usize, Ordering::SeqCst);
    ZST_DEALLOC_CALLS_.store(0usize, Ordering::SeqCst);

    // sized ZST payload + ZST allocator
    let owned: Owned<(), ZstAlloc> = Owned::new((), ZstAlloc);
    assert_eq!(*owned, ());
    drop(owned);

    // empty `[u8]`
    let slice: Owned<[u8], ZstAlloc> = Owned::new_slice(0usize, |_, _| {}, ZstAlloc);
    assert_eq!(slice.len(), 0usize);
    drop(slice);

    // empty `[MaybeUninit<u8>]`
    let uninit: Owned<[MaybeUninit<u8>], ZstAlloc> = Owned::new_uninit_slice(0usize, ZstAlloc);
    assert_eq!(uninit.len(), 0usize);
    drop(uninit);

    // into_raw / from_raw
    let owned: Owned<(), ZstAlloc> = Owned::new((), ZstAlloc);
    let raw = Owned::into_raw(owned);
    let owned = unsafe { Owned::<(), ZstAlloc>::from_raw(raw) };
    drop(owned);

    // into_raw_with_allocator / from_raw_in
    let owned: Owned<(), ZstAlloc> = Owned::new((), ZstAlloc);
    let (raw, alloc) = Owned::into_raw_with_allocator(owned);
    let owned = unsafe { Owned::<(), ZstAlloc>::from_raw_in(raw, alloc) };
    drop(owned);

    // into_inner
    let owned: Owned<(), ZstAlloc> = Owned::new((), ZstAlloc);
    owned.into_inner();

    // leak / from_raw
    let owned: Owned<(), ZstAlloc> = Owned::new((), ZstAlloc);
    let leaked: &mut () = Owned::leak(owned);
    let owned = unsafe { Owned::<(), ZstAlloc>::from_raw(leaked) };
    drop(owned);

    // ZST trait object coercion
    trait ZstTrait {}
    impl ZstTrait for () {}
    let owned: Owned<(), ZstAlloc> = Owned::new((), ZstAlloc);
    let dyn_owned: Owned<dyn ZstTrait, ZstAlloc> = owned;
    drop(dyn_owned);

    assert_eq!(ZST_ALLOC_CALLS_.load(Ordering::SeqCst), 0usize);
    assert_eq!(ZST_DEALLOC_CALLS_.load(Ordering::SeqCst), 0usize);

    // 非 ZST 载荷仍应正常走分配/归还。
    let owned: Owned<u32, ZstAlloc> = Owned::new(7u32, ZstAlloc);
    assert_eq!(*owned, 7u32);
    drop(owned);
    assert_eq!(ZST_ALLOC_CALLS_.load(Ordering::SeqCst), 1usize);
    assert_eq!(ZST_DEALLOC_CALLS_.load(Ordering::SeqCst), 1usize);
}

/// 带 `Drop` 的零尺寸分配器，用于确认 ZST 控制块不分配、但分配器本身仍被析构。
/// A zero-sized allocator with `Drop`, used to confirm that ZST control blocks
/// do not allocate while the allocator itself is still dropped.
static ZST_DROP_ALLOC_DROPS_: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug, Clone)]
struct ZstDropAlloc;

impl Drop for ZstDropAlloc {
    fn drop(&mut self) {
        ZST_DROP_ALLOC_DROPS_.fetch_add(1usize, Ordering::SeqCst);
    }
}

// SAFETY: 实际内存委托给 `Global`；本类型只用于验证 ZST 路径的析构。
// SAFETY: memory is delegated to `Global`; this type only checks ZST drops.
unsafe impl Allocator for ZstDropAlloc {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        assert!(layout.size() > 0usize, "零尺寸控制块不应调用 allocate",);
        Global.allocate(layout)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        assert!(layout.size() > 0usize, "零尺寸控制块不应调用 deallocate",);
        unsafe { Global.deallocate(ptr, layout) }
    }
}

// SAFETY: `ZstDropAlloc` 是零尺寸分配器，克隆与原实例等价。
// SAFETY: `ZstDropAlloc` is a zero-sized allocator; clones are equivalent.
unsafe impl AllocatorClone for ZstDropAlloc {}

/// 测试 ZST 控制块使用 dangling 时不分配，但分配器的 `Drop` 仍会执行。
/// - 手段：用带 `Drop` 的 `ZstDropAlloc` 构造并析构 `Owned<(), _>`，覆盖直接
///   析构、`into_inner`、`into_raw`/`from_raw`、`into_raw_with_allocator` 的
///   move-out 路径，以及高对齐空切片。
/// - 判断：所有路径都不调用 allocate/deallocate；直接析构与经 raw 往返后析构
///   的分配器 Drop 次数符合预期，高对齐空切片可正常析构。
///
/// Test goal: ZST control blocks use dangling without allocating, while the
/// allocator's `Drop` still runs.
/// - Method: build and drop `Owned<(), _>` with a dropping `ZstDropAlloc`,
///   covering plain drop, `into_inner`, raw round-trips, the
///   `into_raw_with_allocator` move-out path, and a highly-aligned empty slice.
/// - Assertion: no allocate/deallocate is called; allocator drop counts match
///   the expected paths, and the highly-aligned empty slice drops cleanly.
#[test]
fn owned_zst_should_drop_zst_allocator_() {
    ZST_DROP_ALLOC_DROPS_.store(0usize, Ordering::SeqCst);

    // plain drop: release 移动 A 到栈上并析构。
    {
        let owned: Owned<(), ZstDropAlloc> = Owned::new((), ZstDropAlloc);
        assert_eq!(*owned, ());
    }
    assert_eq!(ZST_DROP_ALLOC_DROPS_.load(Ordering::SeqCst), 1usize);

    // into_inner：同样在 release 中析构 A。
    let owned: Owned<(), ZstDropAlloc> = Owned::new((), ZstDropAlloc);
    owned.into_inner();
    assert_eq!(ZST_DROP_ALLOC_DROPS_.load(Ordering::SeqCst), 2usize);

    // into_raw / from_raw：重建后析构 A。
    let owned: Owned<(), ZstDropAlloc> = Owned::new((), ZstDropAlloc);
    let raw = Owned::into_raw(owned);
    let owned = unsafe { Owned::<(), ZstDropAlloc>::from_raw(raw) };
    drop(owned);
    assert_eq!(ZST_DROP_ALLOC_DROPS_.load(Ordering::SeqCst), 3usize);

    // into_raw_with_allocator：A 移交给调用方，由调用方析构。
    let owned: Owned<(), ZstDropAlloc> = Owned::new((), ZstDropAlloc);
    let (_, alloc) = Owned::into_raw_with_allocator(owned);
    drop(alloc);
    assert_eq!(ZST_DROP_ALLOC_DROPS_.load(Ordering::SeqCst), 4usize);

    // 高对齐的空切片也应走 dangling 路径。
    let slice: Owned<[u64], ZstDropAlloc> = Owned::new_slice(0usize, |_, _| {}, ZstDropAlloc);
    assert_eq!(slice.len(), 0usize);
    drop(slice);
    assert_eq!(ZST_DROP_ALLOC_DROPS_.load(Ordering::SeqCst), 5usize);
}
