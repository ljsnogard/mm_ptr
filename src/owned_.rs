use core::{
    alloc::{Allocator, AllocError, Layout, LayoutError},
    borrow::{Borrow, BorrowMut},
    cmp,
    fmt,
    marker::{PhantomPinned, Unsize},
    mem::{self, Alignment, ManuallyDrop, MaybeUninit},
    ops::{CoerceUnsized, Deref, DerefMut},
    pin::Pin,
    ptr::{self, NonNull}
};

use abs_mm::res_man::{TrAllocBy, TrBoxed, TrUnique};

use crate::alloc_utils_::handle_alloc_error_;

/// A smart pointer that owns the resource managed by the specified allocator,
/// like a `Box<T>`, and resource can be emplaced during construction.
pub struct Owned<T, A>(NonNull<OwnedInner<T, A>>)
where
    T: ?Sized,
    A: Allocator;

impl<T, A> Owned<T, A>
where
    T: Sized,
    A: Allocator,
{
    #[inline]
    pub fn new(data: T, alloc: A) -> Self {
        let emplace = |m: &mut MaybeUninit<T>| unsafe {
            m.as_mut_ptr().write(data);
        };
        Self::try_emplace(emplace, alloc)
            .unwrap_or_else(|e| handle_alloc_error_::<T>(e))
    }

    #[inline]
    pub fn try_new(data: T, alloc: A) -> Result<Self, AllocError> {
        let emplace = |m: &mut MaybeUninit<T>| unsafe {
            m.as_mut_ptr().write(data);
        };
        Self::try_emplace(emplace, alloc)
    }

    #[inline]
    pub fn emplace<F>(emplace: F, alloc: A) -> Self
    where
        F: FnOnce(&mut MaybeUninit<T>),
    {
        Self::try_emplace(emplace, alloc)
            .unwrap_or_else(|e| handle_alloc_error_::<T>(e))
    }

    #[inline]
    pub fn pin(data: T, alloc: A) -> Pin<Self> {
        let emplace = |m: &mut MaybeUninit<T>| unsafe {
            m.as_mut_ptr().write(data);
        };
        Self::pin_emplace(emplace, alloc)
    }

    #[inline]
    pub fn pin_emplace<F>(emplace: F, alloc: A) -> Pin<Self>
    where
        F: FnOnce(&mut MaybeUninit<T>),
    {
        Self::try_pin_emplace(emplace, alloc)
            .unwrap_or_else(|e| handle_alloc_error_::<T>(e))
    }

    #[inline]
    pub fn try_pin_emplace<F>(
        emplace: F,
        alloc: A,
    ) -> Result<Pin<Self>, AllocError>
    where
        F: FnOnce(&mut MaybeUninit<T>),
    {
        let x = Self::try_emplace(emplace, alloc)?;
        Result::Ok(unsafe { Pin::new_unchecked(x) } )
    }

    pub fn try_emplace<F>(emplace: F, alloc: A) -> Result<Self, AllocError>
    where
        F: FnOnce(&mut MaybeUninit<T>),
    {
        let mem_to_inner = |mem| { mem as *mut OwnedInner<T, A> };
        let value_layout = Layout::new::<T>();
        unsafe {
            let inner = self::try_allocate_for_layout(alloc, value_layout, mem_to_inner)?;
            let inner = &mut *inner;
            let data = inner.data_ptr_mut_().as_ptr() as *mut MaybeUninit<T>;
            emplace(&mut *data);
            Result::Ok(self::from_owned_inner_(inner))
        }
    }

    pub fn into_inner(self) -> T {
        unsafe {
            let mut this = ManuallyDrop::new(self);
            let owned_inner = this.0.as_mut();
            let data = owned_inner.data_ptr_mut_().as_ptr().read();
            owned_inner.release(|_| ());
            data
        }
    }
}

impl<T, A> Owned<[T], A>
where
    T: Sized,
    A: Allocator,
{
    pub fn new_slice<F>(
        len: usize,
        emplace_items: F,
        alloc: A,
    ) -> Self
    where
        F: FnMut(usize, &mut MaybeUninit<T>),
    {
        Self::try_new_slice(len, emplace_items, alloc)
            .unwrap_or_else(|e| handle_alloc_error_::<[T]>(e))
    }

    pub fn try_new_slice<F>(
        len: usize,
        mut emplace_items: F,
        alloc: A,
    ) -> Result<Self, AllocError>
    where
        F: FnMut(usize, &mut MaybeUninit<T>),
    {
        let array_layout = match Layout::array::<T>(len) {
            Result::Ok(x) => x,
            Result::Err(_) => return Result::Err(AllocError),
        };
        unsafe {
            let mut a = Self::try_allocate_for_inner_with_slice(alloc, len, array_layout)?;
            let inner = a.as_mut();
            for (u, x) in inner.data_ptr_mut_().as_mut().iter_mut().enumerate() {
                let m = x as *mut T as *mut MaybeUninit<T>;
                emplace_items(u, &mut *m);
            }
            Result::Ok(self::from_owned_inner_(inner))
        }
    }

    unsafe fn try_allocate_for_inner_with_slice(
        alloc: A,
        len: usize,
        array_layout: Layout,
    ) -> Result<NonNull<OwnedInner<[T], A>>, AllocError> {
        let mem_to_inner = |mem: *mut u8| {
            let p = mem.cast::<T>();
            ptr::slice_from_raw_parts_mut(p, len) as *mut OwnedInner<[T], A>
        };
        let value_layout = array_layout;
        let p = unsafe {
            self::try_allocate_for_layout(alloc, value_layout, mem_to_inner)?
        };
        Result::Ok(unsafe { NonNull::new_unchecked(p) })
    }
}

impl<T, A> Owned<[MaybeUninit<T>], A>
where
    A: Allocator,
{
    /// 构造一个长度为 `len` 的未初始化切片指针，元素类型为 `MaybeUninit<T>`。
    ///
    /// 对外形状对齐 `Box::<[T]>::new_uninit_slice`：返回的指针拥有 `len` 个
    /// 未初始化的槽位，调用方必须逐个写入后才能把内容当作 `[T]` 使用。
    ///
    /// # Panics
    ///
    /// 当 `len` 个 `MaybeUninit<T>` 的布局计算溢出，或分配器无法满足该布局时，
    /// 经 `handle_alloc_error_` panic。
    ///
    /// # Examples
    ///
    /// ```
    /// use abs_mm::CoreAlloc;
    /// use core::mem::MaybeUninit;
    /// use mm_ptr::Owned;
    ///
    /// let mut x: Owned<[MaybeUninit<u32>], CoreAlloc> =
    ///     Owned::new_uninit_slice(3, CoreAlloc::default());
    /// assert_eq!(x.len(), 3);
    /// for (i, m) in x.iter_mut().enumerate() {
    ///     m.write(i as u32);
    /// }
    /// let read: Vec<u32> = x.iter().map(|m| unsafe { *m.assume_init_ref() }).collect();
    /// assert_eq!(read, [0, 1, 2]);
    /// ```
    pub fn new_uninit_slice(len: usize, alloc: A) -> Self {
        Self::try_new_uninit_slice(len, alloc)
            .unwrap_or_else(|e| handle_alloc_error_::<[MaybeUninit<T>]>(e))
    }

    /// [`new_uninit_slice`](Self::new_uninit_slice) 的可失败版本。
    ///
    /// 对外形状对齐 `Box::<[T]>::try_new_uninit_slice`：失败时返回
    /// `Err(AllocError)` 而不是 panic。
    ///
    /// # Errors
    ///
    /// 当 `len` 个 `MaybeUninit<T>` 的布局计算溢出（即 `Layout::array` 失败），
    /// 或分配器无法满足该布局时，返回 `Err(AllocError)`。
    ///
    /// # Examples
    ///
    /// ```
    /// use abs_mm::CoreAlloc;
    /// use core::mem::MaybeUninit;
    /// use mm_ptr::Owned;
    ///
    /// let x: Owned<[MaybeUninit<u32>], CoreAlloc> =
    ///     Owned::try_new_uninit_slice(3, CoreAlloc::default()).unwrap();
    /// assert_eq!(x.len(), 3);
    /// ```
    pub fn try_new_uninit_slice(
        len: usize,
        alloc: A,
    ) -> Result<Self, AllocError> {
        let array_layout = match Layout::array::<MaybeUninit<T>>(len) {
            Result::Ok(x) => x,
            Result::Err(_) => return Result::Err(AllocError),
        };
        unsafe {
            let mut a = Self::try_allocate_for_inner_with_slice(alloc, len, array_layout)?;
            let inner = a.as_mut();
            Result::Ok(self::from_owned_inner_(inner))
        }
    }

    /// 构造一个长度为 `len` 的已零初始化切片指针，元素类型为 `MaybeUninit<T>`。
    ///
    /// 对外形状对齐 `Box::<[T]>::new_zeroed_slice`：返回的指针拥有 `len` 个
    /// 全零字节的槽位；由于元素类型是 `MaybeUninit<T>`，不要求 `T` 具备任何
    /// “可零初始化”约束，某个零值对 `T` 是否合法仍由调用方判定。
    ///
    /// # Panics
    ///
    /// 当 `len` 个 `MaybeUninit<T>` 的布局计算溢出，或分配器无法满足该布局时，
    /// 经 `handle_alloc_error_` panic。
    ///
    /// # Examples
    ///
    /// ```
    /// use abs_mm::CoreAlloc;
    /// use core::mem::MaybeUninit;
    /// use mm_ptr::Owned;
    ///
    /// let x: Owned<[MaybeUninit<u32>], CoreAlloc> =
    ///     Owned::new_zeroed_slice(3, CoreAlloc::default());
    /// let read: Vec<u32> = x.iter().map(|m| unsafe { *m.assume_init_ref() }).collect();
    /// assert_eq!(read, [0, 0, 0]);
    /// ```
    pub fn new_zeroed_slice(len: usize, alloc: A) -> Self {
        Self::try_new_zeroed_slice(len, alloc)
            .unwrap_or_else(|e| handle_alloc_error_::<[MaybeUninit<T>]>(e))
    }

    /// [`new_zeroed_slice`](Self::new_zeroed_slice) 的可失败版本。
    ///
    /// 对外形状对齐 `Box::<[T]>::try_new_zeroed_slice`：失败时返回
    /// `Err(AllocError)` 而不是 panic。
    ///
    /// # Errors
    ///
    /// 当 `len` 个 `MaybeUninit<T>` 的布局计算溢出（即 `Layout::array` 失败），
    /// 或分配器无法满足该布局时，返回 `Err(AllocError)`。
    ///
    /// # Examples
    ///
    /// ```
    /// use abs_mm::CoreAlloc;
    /// use core::mem::MaybeUninit;
    /// use mm_ptr::Owned;
    ///
    /// let x: Owned<[MaybeUninit<u32>], CoreAlloc> =
    ///     Owned::try_new_zeroed_slice(3, CoreAlloc::default()).unwrap();
    /// let read: Vec<u32> = x.iter().map(|m| unsafe { *m.assume_init_ref() }).collect();
    /// assert_eq!(read, [0, 0, 0]);
    /// ```
    pub fn try_new_zeroed_slice(
        len: usize,
        alloc: A,
    ) -> Result<Self, AllocError> {
        let mut x = Self::try_new_uninit_slice(len, alloc)?;
        x.iter_mut().for_each(|m| *m = MaybeUninit::zeroed());
        Result::Ok(x)
    }
}

impl<'a, T, A> Owned<T, A>
where
    T: ?Sized,
    A: 'a + Allocator,
{
    pub fn leak(owned: Owned<T, A>) -> &'a mut T {
        let inner = owned.0.as_ptr();
        core::mem::forget(owned);
        // SAFETY: `owned` 已泄漏，之后不会再有任何别名；`inner` 来自控制块的
        // 原始分配指针，具备可变权限。
        unsafe { &mut (*inner).data_ }
    }
}

impl<T, A> Owned<T, A>
where
    T: ?Sized,
    A: Allocator,
{
    /// Constructs an `Owned<T, A>` from a raw resource.
    ///
    /// After calling this function, the raw resource is owned by the resulting
    /// `Owned<T, A>`. Specifically, the `Owned` destructor will call the
    /// destructor of `T` and free the allocated memory. For this to be safe,
    /// the memory must have been allocated in accordance with the memory
    /// layout used by `Owned<T, A>` .
    ///
    /// # Safety
    ///
    /// This function is unsafe because improper use may lead to
    /// memory problems. For example, a double-free may occur if the
    /// function is called twice on the same raw pointer.
    ///
    /// # Examples
    ///
    /// ```
    /// use abs_mm::CoreAlloc;
    /// use mm_ptr::{Owned, XtMallocOwned};
    ///
    /// let x = CoreAlloc::default().owned("hello".to_owned());
    /// let x_ptr = Owned::leak(x);
    ///
    /// unsafe {
    ///     // Convert back to an `Owned` to prevent leak.
    ///     let x = Owned::<String, CoreAlloc>::from_raw(x_ptr);
    ///     assert_eq!(&*x, "hello");
    ///
    ///     // Further calls to `Owned::from_raw(x_ptr)` would be memory-unsafe.
    /// }
    ///
    /// // The memory was freed when `x` went out of scope above, so `x_ptr` is
    /// // now dangling!
    /// ```
    pub unsafe fn from_raw(raw: *mut T) -> Owned<T, A> {
        unsafe {
            let offset = Self::data_offset_from_inner_base_(raw);

            // Reverse the offset to find the original ArcInner.
            let inner_ptr = raw.byte_sub(offset) as *mut OwnedInner<T, A>;
            self::from_owned_inner_(&mut *inner_ptr)
        }
    }

    pub const fn malloc(&self) -> &A {
        unsafe { self.0.as_ref().allocator() }
    }

    pub const fn as_ptr(&self) -> *const T {
        unsafe { self.0.as_ref().data_ptr().as_ptr() }
    }

    /// 由载荷指针计算控制块内 `alloc_` 字段的地址，**不构造任何引用**。
    ///
    /// 供 `Weak::allocator` 在只持有 `&WeakInner` 时取得分配器地址使用。
    ///
    /// # Safety
    ///
    /// `data` 必须是指向同一 `Owned<T, A>` 控制块载荷的有效指针。
    pub(crate) unsafe fn allocator_ptr_from_data_(data: *const T) -> *const A {
        let offset = unsafe { Self::data_offset_from_inner_base_(data) };
        let inner = unsafe { data.byte_sub(offset) as *const u8 };
        let alloc_offset = mem::offset_of!(OwnedInner<(), A>, alloc_);
        // SAFETY: `OwnedInner` 的 `alloc_` 字段位于控制块内，且 `MaybeUninit<A>`
        // 与 `A` 同地址。
        unsafe { inner.add(alloc_offset) as *const A }
    }

    /// Get the offset within an `OwnedInner` for the payload behind a pointer.
    ///
    /// # Safety
    ///
    /// The pointer must point to (and have valid metadata for) a previously
    /// valid instance of T, but the T is allowed to be dropped.
    unsafe fn data_offset_from_inner_base_(ptr: *const T) -> usize {
        // Align the unsized value to the end of the ArcInner.
        // Because RcBox is repr(C), it will always be the last field in memory.
        // SAFETY: since the only unsized types possible are slices, trait objects,
        // and extern types, the input safety requirement is currently enough to
        // satisfy the requirements of align_of_val_raw; this is an implementation
        // detail of the language that must not be relied upon outside of std.
        unsafe {
            let opt_offset = Self::data_offset_align(mem::align_of_val_raw(ptr));
            let Option::Some(offset) = opt_offset else {
                panic!("Failed getting valid align for pointer {ptr:?}")
            };
            offset
        }
    }

    #[inline]
    fn data_offset_align(align: usize) -> Option<usize> {
        let layout = Layout::new::<OwnedInner<(), A>>();
        let alignment = Alignment::new(align)?;
        let offset = layout.size() + layout.padding_needed_for(alignment);
        Option::Some(offset)
    }
}

/// Allocates an `OwnedInner<T, A>` with sufficient space for
/// a possibly-unsized inner value where the value has the layout provided,
/// returning an error if allocation fails.
///
/// The function `mem_to_arcinner` is called with the data pointer
/// and must return back a (potentially fat)-pointer for the `ArcInner<T>`.
unsafe fn try_allocate_for_layout<T, A>(
    alloc: A,
    value_layout: Layout,
    mem_to_inner: impl FnOnce(*mut u8) -> *mut OwnedInner<T, A>,
) -> Result<*mut OwnedInner<T, A>, AllocError>
where
    T: ?Sized,
    A: Allocator,
{
    let layout = inner_layout_for_value_layout(&alloc, value_layout)
        .map_err(|_| AllocError)?;
    // 与 `Box` 一致：控制块整体为零尺寸时不调用分配器，而是使用对齐的
    // dangling 指针。此时 `T` 和 `A` 都是 ZST，`MaybeUninit<A>` 与 `data_`
    // 的写入/读取都是零字节操作，在 dangling 地址上仍然合法。
    let ptr = if layout.size() == 0usize {
        NonNull::slice_from_raw_parts(layout.dangling_ptr(), 0usize)
    } else {
        let Result::Ok(ptr) = alloc.allocate(layout) else {
            return Result::Err(AllocError)
        };
        ptr
    };
    let inner = unsafe {
        self::initialize_inner(ptr, layout, mem_to_inner, alloc)
    };
    Result::Ok(inner)
}

unsafe fn initialize_inner<T, A>(
    ptr: NonNull<[u8]>,
    layout: Layout,
    mem_to_inner: impl FnOnce(*mut u8) -> *mut OwnedInner<T, A>,
    alloc: A,
) -> *mut OwnedInner<T, A>
where
    T: ?Sized,
    A: Allocator,
{
    let inner = mem_to_inner(ptr.as_non_null_ptr().as_ptr());
    debug_assert_eq!(unsafe { Layout::for_value_raw(inner) }, layout);

    // `alloc_` 以 `MaybeUninit` 保存，保证在 `release` 之前任意时刻都可以
    // 安全地按值取出分配器；写入后它即为已初始化状态。
    unsafe { (&raw mut (*inner).alloc_).write(MaybeUninit::new(alloc)); }
    inner
}


unsafe fn from_owned_inner_<T, A>(
    inner: &mut OwnedInner<T, A>,
) -> Owned<T, A>
where
    T: ?Sized,
    A: Allocator,
{
    Owned(NonNull::new(inner).expect("ptr cannot be null"))
}

/// Calculate layout for `OwnedInner<T>` using the inner value's layout
fn inner_layout_for_value_layout<A>(
    _alloc_hint_: &A,
    layout: Layout,
) -> Result<Layout, LayoutError>
where
    A: Allocator,
{
    // Calculate layout using the given value layout.
    // Previously, layout was calculated on the expression
    // `&*(ptr as *const ArcInner<T>)`, but this created a misaligned
    // reference (see #54908).
    let (layout, _) = Layout::new::<OwnedInner<(), A>>().extend(layout)?;
    Result::Ok(layout.pad_to_align())
}

impl<T, A> Drop for Owned<T, A>
where
    T: ?Sized,
    A: Allocator,
{
    fn drop(&mut self) {
        let inner = unsafe { self.0.as_mut() };
        inner.release(|p|
            unsafe { ptr::drop_in_place(p.as_ptr())}
        );
    }
}

impl<T, U, A> CoerceUnsized<Owned<U, A>> for Owned<T, A>
where
    T: ?Sized + Unsize<U>,
    U: ?Sized,
    A: Allocator,
{}

impl<T, A> Deref for Owned<T, A>
where
    T: ?Sized,
    A: Allocator,
{
    type Target = T;

    fn deref(&self) -> &Self::Target {
        unsafe { self.0.as_ref().data_ptr().as_ref() }
    }
}

impl<T, A> DerefMut for Owned<T, A>
where
    T: ?Sized,
    A: Allocator,
{
    fn deref_mut(&mut self) -> &mut Self::Target {
        unsafe { self.0.as_mut().data_ptr_mut_().as_mut() }
    }
}

impl<T, A> Borrow<T> for Owned<T, A>
where
    T: ?Sized,
    A: Allocator,
{
    fn borrow(&self) -> &T {
        self.deref()
    }
}

impl<T, A> BorrowMut<T> for Owned<T, A>
where
    T: ?Sized,
    A: Allocator,
{
    fn borrow_mut(&mut self) -> &mut T {
        self.deref_mut()
    }
}

impl<T, A> cmp::PartialEq for Owned<T, A>
where
    T: ?Sized,
    A: Allocator,
{
    fn eq(&self, other: &Self) -> bool {
        ptr::eq(self.0.as_ptr(), other.0.as_ptr())
    }
}

impl<T, A> cmp::Eq for Owned<T, A>
where
    T: ?Sized,
    A: Allocator,
{}

impl<T, A> fmt::Pointer for Owned<T, A>
where
    T: ?Sized,
    A: Allocator,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ptr = self.as_ptr();
        ptr.fmt(f)
    }
}

/// 为 `Owned<T, A>` 提供不依赖类型参数的调试输出。
///
/// 该实现不要求 `T: Debug`，也不要求 `A: Debug`，任何 `Owned<T, A>` 自身
/// 都无条件地实现 `fmt::Debug`；输出形式为元组结构体风格，字段是内部指针地址。
///
/// # Examples
///
/// ```
/// use abs_mm::CoreAlloc;
/// use mm_ptr::{Owned, XtMallocOwned};
///
/// // 刻意没有实现 `Debug` 的类型。
/// struct NotDebug;
///
/// let x: Owned<NotDebug, CoreAlloc> = CoreAlloc::default().owned(NotDebug);
/// assert!(format!("{x:?}").starts_with("Owned(0x"));
/// ```
impl<T, A> fmt::Debug for Owned<T, A>
where
    T: ?Sized,
    A: Allocator,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Owned").field(&self.0).finish()
    }
}

impl<T, A> fmt::Display for Owned<T, A>
where
    T: ?Sized + fmt::Display,
    A: Allocator,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.deref().fmt(f)
    }
}

impl<T, A> TrAllocBy for Owned<T, A>
where
    T: ?Sized,
    A: Allocator,
{
    type Alloc = A;

    fn mem_alloc(&self) -> &Self::Alloc {
        self.malloc()
    }
}

impl<T, A> TrBoxed for Owned<T, A>
where
    T: ?Sized,
    A: Allocator,
{
    type Item = T;
}

impl<T, A> TrUnique for Owned<T, A>
where
    T: ?Sized,
    A: Allocator,
{}

// SAFETY: `Owned<T, A>` 拥有 `OwnedInner<T, A>`，其中同时内嵌了 `A` 与 `T`，
// 因此与 `Box<T, A>`（其 `Send`/`Sync` 由字段自动推导）的约束一致：
// - `Send` 要求 `T: Send`（`T` 会随指针跨线程析构）与 `A: Send`
//   （`A` 会随指针跨线程使用，并在该线程执行 `deallocate`）；
// - `Sync` 要求 `T: Sync` 与 `A: Sync`（`&Owned` 可跨线程共享，而 `Deref`
//   与 `Owned::malloc` 分别由 `&Owned` 交出 `&T` 与 `&A`）。
unsafe impl<T, A> Send for Owned<T, A>
where
    T: ?Sized + Send,
    A: Allocator + Send,
{}

// SAFETY: 见上面的 `Send` 实现。`Box<T, A>` 的自动推导同时要求 `A: Sync`，
// 这里必须显式写出，否则 `&Owned` 可以在多个线程上并发取得同一个 `&A`。
unsafe impl<T, A> Sync for Owned<T, A>
where
    T: ?Sized + Sync,
    A: Allocator + Sync,
{}

pub trait XtMallocOwned
where
    Self: Sized + Allocator,
{
    fn owned<T>(self, t: T) -> Owned<T, Self>;
}

impl<A> XtMallocOwned for A
where
    A: Sized + Allocator,
{
    fn owned<T>(self, t: T) -> Owned<T, Self> {
        Owned::<T, A>::new(t, self)
    }
}

#[derive(Debug)]
#[repr(C)]
struct OwnedInner<T, A>
where
    T: ?Sized,
    A: Allocator,
{
    _pin_: PhantomPinned,
    /// 以 `MaybeUninit<A>` 保存：`release` 需要先把 `A` 按值移动到栈上，
    /// 用它归还控制块内存后再析构它；`MaybeUninit` 让控制块在「分配器已被
    /// move 出」的瞬间仍然是合法值（不会因字段未初始化而产生 UB）。
    alloc_: MaybeUninit<A>,
    data_: T,
}

impl<T, A> OwnedInner<T, A>
where
    T: ?Sized,
    A: Allocator,
{
    pub const fn allocator(&self) -> &A {
        // SAFETY: `alloc_` 在 `initialize_inner` 中写入，且只有 `release`
        // 会把它的值 move 出去；此后控制块不再被访问。
        unsafe { self.alloc_.assume_init_ref() }
    }

    pub const fn data_ptr(&self) -> NonNull<T> {
        // 只读投影：用原始借用取地址，避免把 `&T` 转成可写指针。
        unsafe { NonNull::new_unchecked(&raw const self.data_ as *mut T) }
    }

    fn data_ptr_mut_(&mut self) -> NonNull<T> {
        // 可变投影：从 `&mut self` 派生，保留写权限与 DST 元数据。
        unsafe { NonNull::new_unchecked(&raw mut self.data_) }
    }
}

impl<T, A> OwnedInner<T, A>
where
    T: ?Sized,
    A: Allocator,
{
    pub fn release(
        &mut self,
        may_drop: impl FnOnce(NonNull<T>),
    ) {
        let layout = Layout::for_value(self);
        let data = self.data_ptr_mut_();
        // 先把分配器按值移动到栈上。控制块的 `alloc_` 是 `MaybeUninit<A>`，
        // 因此这次 move 之后 `*self` 仍然是一个合法的 `MaybeUninit` 值，
        // 可以继续读取 `data_`（下方已提前取出 `data` 指针）。
        let alloc = unsafe { self.alloc_.assume_init_read() };
        may_drop(data);
        if layout.size() != 0usize {
            let ptr = unsafe {
                NonNull::new_unchecked(self as *mut _ as *mut u8)
            };
            // SAFETY: `ptr`/`layout` 恰好描述 `self` 所在的这块分配，且该分配
            // 由 `alloc` 分配；`release` 只会在控制块生命周期结束时调用一次。
            unsafe { alloc.deallocate(ptr, layout) };
        }
        // 控制块内存已归还（零尺寸时本来就没有分配），栈上的分配器副本可以
        // 安全析构。
        drop(alloc);
    }
}

// ---------------------------------------------------------------------------
// 对标 `Box<T, A>` 中**既有 API 无法替代**的部分。
//
// 取舍原则：`Owned` 已有 `new` / `emplace` / `pin_emplace` / `into_inner` /
// `leak` / `from_raw` / `malloc` / `as_ptr`，因此不再重复以下纯换名或纯便利的包装：
// - `try_pin`（`try_pin_emplace` 已覆盖）、`new_uninit` / `new_zeroed`
//   （`new(MaybeUninit::uninit()/zeroed(), alloc)` 已覆盖）；
// - `into_pin`（`Owned` 是 `Unpin`，`Pin::new` 即可）、`from_non_null` /
//   `into_non_null`（`from_raw` / `into_raw` + `NonNull::new_unchecked` 即可）；
// - `clone_from_ref`（`new(src.clone(), alloc)` 即可）、`take`（`into_raw` +
//   `from_raw` 即可）、`map`（`into_inner` + `new` 即可）；
// - `AsRef` / `AsMut`（`Deref` / `DerefMut` 已覆盖）、`Default` / `From<T>`
//   （要求 `A: Default`，把「缺省分配器」误当成通用约定）；
// - `Ord` / `Hash`（与既有 `PartialEq` 的地址语义绑定，不引入与 `Box` 值语义
//   混淆的第二种比较口径）、`Future`（`Pin<Owned<F>>` 已由 core 的 `Pin`
//   blanket 提供 `Future`）。
// ---------------------------------------------------------------------------

impl<T, A> Owned<T, A>
where
    T: Sized,
    A: Allocator,
{
    /// [`pin`](Self::pin) 的可失败版本（对齐 `Arc::try_pin`）。
    ///
    /// # Errors
    ///
    /// 分配器无法满足 `OwnedInner<T, A>` 的布局时返回 [`AllocError`]。
    pub fn try_pin(data: T, alloc: A) -> Result<Pin<Self>, AllocError> {
        let emplace = |m: &mut MaybeUninit<T>| unsafe {
            m.as_mut_ptr().write(data);
        };
        Self::try_pin_emplace(emplace, alloc)
    }
}

impl<T, A> Owned<MaybeUninit<T>, A>
where
    A: Allocator,
{
    /// 把 `value` 写入未初始化的指针，并转换为 `Owned<T, A>`（对齐 `Box::write`）。
    ///
    /// 与 `into_inner` + `Owned::new` 的区别：本方法复用原分配，不会「取出
    /// `MaybeUninit<T>` → 释放控制块 → 再按 `T` 重新分配」。
    ///
    /// # Panics
    ///
    /// 不分配、不 panic。
    pub fn write(this: Self, value: T) -> Owned<T, A> {
        unsafe {
            let inner = this.0.as_ptr();
            (&raw mut (*inner).data_ as *mut T).write(value);
            let raw = Owned::into_raw(this);

            // SAFETY: `MaybeUninit<T>` 与 `T` 同大小、同对齐；`into_raw` 之后同一
            // 块分配由返回的 `Owned<T, A>` 接管，`from_raw` 反推控制块的偏移只依赖
            // 对齐，因而两者一致。
            Owned::from_raw(raw as *mut T)
        }
    }

    /// 把已初始化的 `Owned<MaybeUninit<T>, A>` 转换为 `Owned<T, A>`（对齐
    /// `Box::assume_init`）。
    ///
    /// # Safety
    ///
    /// 调用方必须保证该槽位确实已经被初始化。
    pub unsafe fn assume_init(this: Self) -> Owned<T, A> {
        let raw = Self::into_raw(this);
        unsafe { Owned::from_raw(raw as *mut T) }
    }

    /// 取未初始化槽位的可变指针（对齐 `Box::as_mut_ptr`）。
    pub fn as_mut_ptr(this: &mut Self) -> *mut T {
        let inner = this.0.as_ptr();
        // SAFETY: 从控制块的原始分配指针直接投影，保留整块分配的 provenance。
        unsafe { &raw mut (*inner).data_ as *mut T }
    }
}

impl<T, A> Owned<[MaybeUninit<T>], A>
where
    A: Allocator,
{
    /// 把已全部初始化的未初始化切片转换为 `Owned<[T], A>`（对齐
    /// `Box::<[T]>::assume_init`）。
    ///
    /// # Safety
    ///
    /// 调用方必须保证切片中的每个槽位都已经初始化。
    pub unsafe fn assume_init(this: Self) -> Owned<[T], A> {
        let raw = Self::into_raw(this);
        unsafe { Owned::from_raw(raw as *mut [T]) }
    }
}

impl<T, A> Owned<T, A>
where
    T: ?Sized,
    A: Allocator,
{
    /// 交出所有权并返回载荷指针，**不释放分配**（对齐 `Box::into_raw`）。
    ///
    /// 与 [`into_inner`](Self::into_inner) 的区别：`into_inner` 取出载荷后会把
    /// 控制块归还分配器；`into_raw` 保留控制块，供 [`from_raw`](Self::from_raw)
    /// 重建。与 [`leak`](Self::leak) 的区别：`leak` 的语义是「永不回收」，返回
    /// 借用；`into_raw` 的语义是「所有权暂时转移」，可用 `from_raw` 取回。
    pub fn into_raw(this: Self) -> *mut T {
        let this = ManuallyDrop::new(this);
        let inner = this.0.as_ptr();
        // SAFETY: `inner` 来自控制块的原始分配指针；返回载荷的可写指针，
        // 控制块仍保持已分配，供 `from_raw` 取回。
        unsafe { &raw mut (*inner).data_ }
    }

    /// 交出所有权并返回载荷指针与一份分配器克隆（对齐
    /// `Box::into_raw_with_allocator`）。
    ///
    /// 与 [`malloc`](Self::malloc) 的区别：`malloc` 只借出 `&A`；本方法把 `A`
    /// 移交给调用方，因而即使 `A: !Clone` 也能在 [`from_raw_in`](Self::from_raw_in)
    /// 配对重建时使用。
    pub fn into_raw_with_allocator(this: Self) -> (*mut T, A) {
        let this = ManuallyDrop::new(this);
        let inner = this.0.as_ptr();
        // SAFETY: `inner` 来自控制块的原始分配指针。这里从它直接做原始字段
        // 投影，返回的指针保留整个分配的 provenance；`alloc_` 仍处于已初始化
        // 状态，按值 move 给调用方，等待 `from_raw_in` 写回。
        let data = unsafe { &raw mut (*inner).data_ };
        let alloc = unsafe { (*inner).alloc_.assume_init_read() };
        (data, alloc)
    }

    /// 由载荷指针与分配器重新接管所有权（对齐 `Box::from_raw_in`）。
    ///
    /// # Safety
    ///
    /// 除 [`from_raw`](Self::from_raw) 的要求外，`alloc` 还必须是该控制块原先的
    /// 分配器（通常来自 [`into_raw_with_allocator`](Self::into_raw_with_allocator)）。
    pub unsafe fn from_raw_in(raw: *mut T, alloc: A) -> Self {
        let this = unsafe { Self::from_raw(raw) };
        let inner = this.0.as_ptr();
        unsafe {
            ptr::write(&raw mut (*inner).alloc_, MaybeUninit::new(alloc));
        }
        this
    }

    /// 由 [`NonNull`] 重新接管所有权（对齐 `Box::from_non_null`）。
    ///
    /// # Safety
    ///
    /// 与 [`from_raw`](Self::from_raw) 相同。
    pub unsafe fn from_non_null(raw: NonNull<T>) -> Self {
        unsafe { Self::from_raw(raw.as_ptr()) }
    }

    /// 交出所有权并返回 [`NonNull`]（对齐 `Box::into_non_null`）。
    pub fn into_non_null(this: Self) -> NonNull<T> {
        unsafe { NonNull::new_unchecked(Self::into_raw(this)) }
    }
    /// 把 `Owned` 转换为 [`Pin`]（对齐 `Box::into_pin`）。
    ///
    /// 载荷在堆上且控制块带 `PhantomPinned`，因此只要交出所有权就满足 pin 约束。
    pub fn into_pin(this: Self) -> Pin<Self> {
        unsafe { Pin::new_unchecked(this) }
    }

    /// 从引用克隆出新 `Owned`（对齐 `Box::clone_from_ref`）。
    pub fn clone_from_ref(src: &T, alloc: A) -> Self
    where
        T: Clone,
    {
        Self::new(src.clone(), alloc)
    }

    /// [`clone_from_ref`](Self::clone_from_ref) 的可失败版本。
    ///
    /// # Errors
    ///
    /// 分配失败时返回 [`AllocError`]。
    pub fn try_clone_from_ref(src: &T, alloc: A) -> Result<Self, AllocError>
    where
        T: Clone,
    {
        Self::try_new(src.clone(), alloc)
    }
}

impl<T, A> Owned<T, A>
where
    T: Sized,
    A: Allocator + Clone,
{
    /// 取出载荷、用 `f` 映射后放进新分配的 `Owned<U, A>`（对齐 `Box::map`）。
    ///
    /// 与 `Box::map` 的差别：这里不复用原分配（自定义分配器的控制块布局随 `U`
    /// 变化），而是「取出 → 释放旧块 → 按新布局分配」。
    pub fn map<U, F>(this: Self, f: F) -> Owned<U, A>
    where
        F: FnOnce(T) -> U,
    {
        let alloc = this.malloc().clone();
        let value = Self::into_inner(this);
        Owned::new(f(value), alloc)
    }

    /// 取出载荷并返回它，同时留下一个未初始化的同布局槽位（对齐 `Box::take`）。
    ///
    /// 原分配被复用，不再额外分配。
    pub fn take(this: Self) -> (T, Owned<MaybeUninit<T>, A>) {
        let this = ManuallyDrop::new(this);
        let inner = this.0.as_ptr();
        let data_ptr = unsafe { &raw mut (*inner).data_ };
        let data = unsafe { data_ptr.read() };
        // SAFETY: 载荷已被读出，原分配仍由返回的 `Owned<MaybeUninit<T>, A>` 接管；
        // 两种类型的控制块布局只差在数据字段的类型（同大小、同对齐）。
        let uninit = unsafe { Owned::from_raw(data_ptr as *mut MaybeUninit<T>) };
        (data, uninit)
    }
}

impl<T, A> Owned<[T], A>
where
    A: Allocator,
{
    /// 当切片长度恰为 `N` 时转换为定长数组指针（对齐 `Box::<[T]>::into_array`）。
    ///
    /// `Deref` 只能借用切片，无法把元素按值搬进数组；本方法复用原控制块。
    ///
    /// # Errors
    ///
    /// 长度不匹配时把原指针原样返回。
    pub fn into_array<const N: usize>(this: Self) -> Result<Owned<[T; N], A>, Self> {
        if this.len() != N {
            return Result::Err(this);
        }
        let raw = Self::into_raw(this) as *mut T;
        let array = raw as *mut [T; N];
        // SAFETY: 长度已校验；`[T; N]` 与 `[T]` 的布局相同，`from_raw` 反推控制块
        // 只依赖对齐。
        Result::Ok(unsafe { Owned::from_raw(array) })
    }
}

impl<T, A> AsRef<T> for Owned<T, A>
where
    T: ?Sized,
    A: Allocator,
{
    fn as_ref(&self) -> &T {
        self
    }
}

impl<T, A> AsMut<T> for Owned<T, A>
where
    T: ?Sized,
    A: Allocator,
{
    fn as_mut(&mut self) -> &mut T {
        self
    }
}

impl<T, A> Clone for Owned<T, A>
where
    T: Clone,
    A: Allocator + Clone,
{
    fn clone(&self) -> Self {
        Self::new((**self).clone(), self.malloc().clone())
    }
}

impl<T, A> Default for Owned<T, A>
where
    T: Default,
    A: Default + Allocator,
{
    fn default() -> Self {
        Self::new(T::default(), A::default())
    }
}

impl<T, A> From<T> for Owned<T, A>
where
    A: Default + Allocator,
{
    fn from(value: T) -> Self {
        Self::new(value, A::default())
    }
}

impl<F, A> core::future::Future for Owned<F, A>
where
    F: ?Sized + core::future::Future + Unpin,
    A: Allocator,
{
    type Output = F::Output;

    fn poll(
        self: Pin<&mut Self>,
        cx: &mut core::task::Context<'_>,
    ) -> core::task::Poll<Self::Output> {
        let this = self.get_mut();
        core::future::Future::poll(Pin::new(&mut **this), cx)
    }
}
/// 把任意 `core::error::Error` 错误装箱成 `Owned<dyn Error, Global>`。
///
/// 这是 `?` 运算符在「函数返回 `Result<_, Owned<dyn Error, Global>>`」时所需的
/// 便利实现，对应标准库的 `impl From<E> for Box<dyn Error + Send + Sync>`。
impl<E> From<E> for Owned<dyn core::error::Error + Send + Sync + 'static, alloc::alloc::Global>
where
    E: core::error::Error + Send + Sync + 'static,
{
    fn from(error: E) -> Self {
        let owned: Owned<E, alloc::alloc::Global> =
            Owned::new(error, alloc::alloc::Global);
        owned
    }
}

#[cfg(test)]
mod tests_ {
    use std::{
        alloc::Allocator,
        mem::MaybeUninit,
        ops::Deref,
        sync::{Arc, Weak},
        vec::Vec,
    };
    use abs_mm::CoreAlloc;

    use super::{Owned, XtMallocOwned};

    /// 用于验证 `Debug` 实现不依赖 `T: Debug` 的载荷类型，刻意不派生 `Debug`。
    struct NotDebug;

    /// 测试 `Owned<T, A>` 在载荷类型未实现 `Debug` 时依然实现 `fmt::Debug`。
    /// - 手段：以刻意未实现 `Debug` 的 `NotDebug` 作为载荷、`CoreAlloc` 作为分配器，
    ///   构造 `Owned<NotDebug, CoreAlloc>`，再用 `format!("{x:?}")` 格式化该指针；
    ///   同时在测试体内定义一个只声明 `T: ?Sized`、`A: Allocator` 的泛型函数，
    ///   在其函数体中把 `Owned<T, A>` 交给仅接受 `Debug` 类型的断言函数。
    /// - 判断：格式化结果以 `"Owned(0x"` 开头，说明输出内容是内部指针地址；
    ///   泛型函数体在编译期仅依据已声明约束检查，能通过即证明 `fmt::Debug`
    ///   实现未隐藏 `T: Debug` / `A: Debug` 约束，若将来被加上则此处编译失败。
    #[test]
    fn debug_should_work_without_t_debug_() {
        fn assert_debug<T: ?Sized + core::fmt::Debug>() {}
        fn assert_debug_bounds_are_unconditional<T: ?Sized, A: Allocator>() {
            assert_debug::<Owned<T, A>>();
        }
        assert_debug_bounds_are_unconditional::<NotDebug, CoreAlloc>();

        let x: Owned<NotDebug, CoreAlloc> = CoreAlloc::new().owned(NotDebug);
        let displayed = std::format!("{x:?}");
        assert!(
            displayed.starts_with("Owned(0x"),
            "unexpected debug output: {displayed}",
        );
    }

    /// 测试 `Owned<[MaybeUninit<T>], A>` 的 uninit/zeroed slice 构造函数。
    /// - 手段：用 `CoreAlloc` 分别调用 `Owned::<[MaybeUninit<usize>], _>::new_uninit_slice`、
    ///   `new_zeroed_slice` 与 `try_new_uninit_slice` 构造长度 4 的切片指针，读取
    ///   zeroed 版本的元素；最后用 `usize::MAX` 长度调用 `try_new_zeroed_slice`
    ///   以触发布局溢出。
    /// - 判断：各构造函数的返回类型均为 `Owned<[MaybeUninit<usize>], CoreAlloc>`
    ///   （由类型标注与 `len()` 断言保证），zeroed 版本每个元素 `assume_init` 后都是 0，
    ///   且布局溢出时 `try_new_zeroed_slice` 返回 `Err(AllocError)` 而不是 panic。
    #[test]
    fn new_uninit_and_zeroed_slice_should_match_box_shape_() {
        const LEN: usize = 4;
        let uninit: Owned<[MaybeUninit<usize>], CoreAlloc> =
            Owned::new_uninit_slice(LEN, CoreAlloc::new());
        assert_eq!(uninit.len(), LEN);
        drop(uninit);

        let try_uninit: Owned<[MaybeUninit<usize>], CoreAlloc> =
            Owned::try_new_uninit_slice(LEN, CoreAlloc::new()).unwrap();
        assert_eq!(try_uninit.len(), LEN);
        drop(try_uninit);

        let zeroed: Owned<[MaybeUninit<usize>], CoreAlloc> =
            Owned::new_zeroed_slice(LEN, CoreAlloc::new());
        assert_eq!(zeroed.len(), LEN);
        for m in zeroed.iter() {
            assert_eq!(unsafe { m.assume_init() }, 0usize);
        }
        drop(zeroed);

        let overflow = Owned::<[MaybeUninit<usize>], CoreAlloc>::try_new_zeroed_slice(
            usize::MAX,
            CoreAlloc::new(),
        );
        assert!(overflow.is_err());
    }

    #[test]
    fn coercion_should_work() {
        let p: Owned<dyn Allocator, CoreAlloc> =
            Owned::new(CoreAlloc::new(), CoreAlloc::new());
        drop(p);
        let p: Owned<[usize], CoreAlloc> =
            Owned::new([0usize; 10], CoreAlloc::new());
        drop(p);
    }

    #[test]
    fn drop_owned_should_drop_item() {
        let u = CoreAlloc::new().owned(Arc::new(0usize));
        let w = Arc::downgrade(u.deref());
        drop(u);
        assert!(w.upgrade().is_none());
    }

    #[test]
    fn into_inner_should_not_drop_item() {
        let u = CoreAlloc::new().owned(Arc::new(0usize));
        let w = Arc::downgrade(u.deref());
        assert_eq!(w.strong_count(), 1);
        let x = u.into_inner();
        assert_eq!(w.strong_count(), 1);
        drop(x);
        assert!(w.upgrade().is_none());
    }

    #[test]
    fn leak_owned_should_not_drop_item() {
        let u = CoreAlloc::new().owned(Arc::new(0usize));
        let w = Arc::downgrade(u.deref());
        let a = Owned::leak(u);
        assert_eq!(w.strong_count(), 1);
        unsafe {
            drop(Owned::<Arc<usize>, CoreAlloc>::from_raw(a));
        }
        assert!(w.upgrade().is_none());
    }

    #[test]
    fn drop_owned_slice_should_drop_all_items() {
        let u_slice = Owned::new_slice(
            16usize,
            |_, m| { m.write(Arc::new(0usize)); },
            CoreAlloc::new()
        );
        let w_slice: Vec<Weak<usize>> = u_slice
            .deref()
            .iter()
            .map(Arc::downgrade)
            .collect();
        drop(u_slice);
        assert!(w_slice.iter().all(|w| w.upgrade().is_none()));
    }

    /// 测试 `Owned<T, A>` 的 `Send`/`Sync` 约束形状与 `Box<T, A>` 对齐。
    /// - 手段：定义只声明 `T: ?Sized + Send + Sync`、`A: Allocator + Send + Sync`
    ///   的泛型函数，在其中把 `Owned<T, A>` 交给只接受 `Send` 或只接受 `Sync`
    ///   的断言函数；再以 `CoreAlloc` 实例化该泛型函数。
    /// - 判断：该泛型函数体仅凭上述边界即可通过编译，说明 `Owned` 的两个 impl 不严于
    ///   `Box<T, A>` 的自动推导约束（`T: Send + A: Send` 与 `T: Sync + A: Sync`）；
    ///   若将来有人添加额外约束，本测试会编译失败。约束的下界（即 `A: !Send`
    ///   或 `A: !Sync` 时不得实现 `Send`/`Sync`）无法用正向断言表达，由 impl 的
    ///   `where` 子句与 `// SAFETY:` 注释共同保证。
    #[test]
    fn send_sync_bounds_should_match_box_() {
        fn assert_send<T: ?Sized + Send>() {}
        fn assert_sync<T: ?Sized + Sync>() {}
        fn check<T: ?Sized + Send + Sync, A: Allocator + Send + Sync>() {
            assert_send::<Owned<T, A>>();
            assert_sync::<Owned<T, A>>();
        }
        check::<u8, CoreAlloc>();
    }

    /// 测试未初始化构造、写入与 `assume_init` 的往返。
    /// - 手段：用 `Owned::new_uninit` 构造未初始化槽位，经 `Owned::write` 写入 7，
    ///   再以 `Owned::new_zeroed` 构造零值槽位并在 `assume_init` 后读取。
    /// - 判断：写入后读到 7；零值槽位读回 0；`write` 与 `assume_init` 不 panic。
    ///
    /// Test goal: uninit construction, write and assume_init round-trip.
    /// - Method: build an uninit slot with `Owned::new_uninit`, write 7 via
    ///   `Owned::write`; build a zeroed slot with `Owned::new_zeroed` and read it
    ///   after `assume_init`.
    /// - Assertion: the written slot reads 7; the zeroed slot reads 0; no panic occurs.
    #[test]
    fn owned_uninit_write_assume_init_roundtrip_() {
        let slot: Owned<MaybeUninit<u32>, CoreAlloc> =
            Owned::new(MaybeUninit::uninit(), CoreAlloc::new());
        let written = Owned::write(slot, 7u32);
        assert_eq!(*written, 7u32);

        let zeroed: Owned<MaybeUninit<u32>, CoreAlloc> =
            Owned::new(MaybeUninit::zeroed(), CoreAlloc::new());
        let read = unsafe { Owned::<MaybeUninit<u32>, CoreAlloc>::assume_init(zeroed) };
        assert_eq!(*read, 0u32);
    }

    /// 测试 `into_raw` / `from_raw` / `from_raw_in` 的所有权往返。
    /// - 手段：构造 `Owned`，经 `into_raw` 取出指针再由 `from_raw` 接管；另一份经
    ///   `into_raw_with_allocator` 取出 `(指针, 分配器)` 后由 `from_raw_in` 重建。
    /// - 判断：两次往返后载荷值不变，且析构时无 double-free（测试不 panic）。
    ///
    /// Test goal: ownership round-trip through raw pointers.
    /// - Method: take a pointer via `into_raw` and take it back via `from_raw`;
    ///   separately take `(ptr, alloc)` via `into_raw_with_allocator` and rebuild with
    ///   `from_raw_in`.
    /// - Assertion: both round-trips preserve the value and drop without a double free.
    #[test]
    fn owned_raw_pointer_roundtrip_() {
        let owned: Owned<u32, CoreAlloc> = Owned::new(11u32, CoreAlloc::new());
        let raw = Owned::into_raw(owned);
        let owned = unsafe { Owned::<u32, CoreAlloc>::from_raw(raw) };
        assert_eq!(*owned, 11u32);

        let owned: Owned<u32, CoreAlloc> = Owned::new(13u32, CoreAlloc::new());
        let (raw, alloc) = Owned::into_raw_with_allocator(owned);
        let owned = unsafe { Owned::<u32, CoreAlloc>::from_raw_in(raw, alloc) };
        assert_eq!(*owned, 13u32);
    }

    /// 测试 `into_array` 的无拷贝转换与 `Clone` 的深拷贝。
    /// - 手段：把 `[u32; 3]` 的 `Owned` 强转成切片后 `Owned::into_array::<3>`；
    ///   另对一份 `Owned` 调用 `clone()` 后比较两者的载荷与指针。
    /// - 判断：`into_array` 成功且长度匹配；克隆出的句柄载荷相等但地址不同
    ///   （深拷贝，而非共享）。
    ///
    /// Test goal: the allocation-preserving `into_array` conversion and deep `Clone`.
    /// - Method: coerce an `[u32; 3]` `Owned` to a slice and call
    ///   `Owned::into_array::<3>`; separately `clone()` an `Owned` and compare both
    ///   payload and pointers.
    /// - Assertion: `into_array` succeeds with the right length; the clone has an equal
    ///   payload but a different address (deep copy, not shared).
    #[test]
    fn owned_into_array_and_clone_() {
        let array: Owned<[u32; 3], CoreAlloc> =
            Owned::new([1u32, 2u32, 3u32], CoreAlloc::new());
        let slice: Owned<[u32], CoreAlloc> = array;
        let array = Owned::into_array::<3>(slice).ok().unwrap();
        assert_eq!(array.len(), 3usize);

        let original: Owned<u32, CoreAlloc> = Owned::new(9u32, CoreAlloc::new());
        let cloned = original.clone();
        assert_eq!(*cloned, 9u32);
        assert!(!core::ptr::eq(original.as_ptr(), cloned.as_ptr()));
    }
}
