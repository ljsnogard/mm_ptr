# dev-notes

本目录记录 `mm_ptr` 的长期设计摘要、技术原理与 GitHub issue 索引。

## 问题跟踪与设计讨论（issue-first，2026-12-06 起）

本项目管理约定与工作区 `old-cantare/AGENTS.md` §0/§11 一致：

- **所有新问题、缺口、待决设计细节**：先在 [GitHub Issues](https://github.com/ljsnogard/mm_ptr/issues)
  开 issue，并在 issue 内讨论、定稿；issue 是问题与设计决策的唯一事实来源。
- **dev-notes 只做三件事**：① 本文件维护的 issue 索引；② 本地想法/草稿讨论；
  ③ issue 定稿后的稳定结论摘要（标注 `定稿于 #N`）。
- **不得在本目录内定稿设计决策**；与 issue 或最新代码冲突时，以两者为准。
- 交接提示词只列「必读 dev-note + 必须跟进/关闭的 issue」，不内联易过时的方案细节。


### issue 索引

（新增 issue 时在此登记；关闭的保留编号并标注状态）

- [#1](https://github.com/ljsnogard/mm_ptr/issues/1)
  - 标题：`OwnedInner`/`SharedInner` 内嵌的 `Allocator` 在控制块释放时未被析构
  - 状态：已关闭（commit `06af41f`；回归测试 `tests/alloc_drop_.rs`）
  - 结论摘要：控制块的 `alloc_` 改为 `MaybeUninit<A>`；释放时先
    `assume_init_read()` 把 `A` 移到栈上，用该实例 `deallocate` 归还控制块，
    再 `drop(alloc)`。定稿于 #1。
- [#2](https://github.com/ljsnogard/mm_ptr/issues/2)
  - 标题：最后一个 `Weak` 先于 `Shared` 释放时 `WeakInner` 及其分配器整体泄漏
  - 状态：已关闭（commit `06af41f`）
  - 结论摘要：弱计数改为 Arc 式：`WeakInner` 初始计数 1 代表 `SharedInner`
    的引用，每个 `Weak` +1，归零者释放。Shared 全析构后仍有 Weak 时，
    `WeakInner` 按设计继续保留到最后一个 Weak 析构。定稿于 #2。
- [#3](https://github.com/ljsnogard/mm_ptr/issues/3)
  - 标题：`data_ptr` 从 `&self` 构造可写指针，`DerefMut`/`get_mut` 等路径存在
    provenance UB
  - 状态：已关闭（commit `06af41f`）
  - 结论摘要：`data_ptr` 只做 `&raw const` 投影，新增 `data_ptr_mut_(&mut self)`
    用 `&raw mut` 取地址；`SharedInner` 的原子字段改为直接 `&self` 访问；
    `Shared`/`Weak` 句柄全程保存分配 provenance。定稿于 #3。
- [#4](https://github.com/ljsnogard/mm_ptr/issues/4)
  - 标题：`leak`/`try_leak` 返回的 `&mut T` 无法安全反推控制块，
    `from_raw`/`try_from_raw` 路径存在 provenance UB
  - 状态：待修复
  - 摘要：`&mut T` 的 provenance 不覆盖控制块头。候选方案：新增
    `leak_raw`/`try_leak_raw` 返回整块分配指针，或改为持有完整指针的守卫类型
    （涉及公开 API，需先定稿）。
- [#5](https://github.com/ljsnogard/mm_ptr/issues/5)
  - 标题：`OwnedInner` 在 `T`/`A` 均为 ZST 时产生零尺寸分配，触发 `alloc(0)` UB
  - 状态：已修复（本地 commit `6bd00d9`；待推送/合并后关闭）
  - 结论摘要：与 `Box` 一致，控制块整体为零尺寸时不调用分配器，改用
    `layout.dangling_ptr()`；`release` 仅在 layout 非零时 deallocate，A 仍
    先移到栈上再析构。ZST 的读写/drop 对对齐 dangling 地址合法。定稿于 #5。


## 文件命名与写作约定

- 文件名：`YYYY-MM-DD-<topic>.md`；同一天同一主题追加到已有文件。
- 每篇开头先写当前结论/状态，再按「背景 → 候选方案 → 决策 → 后果」记录因果链。
- 设计细节的定稿讨论记在 issue；本目录只保留摘要、本地草稿与指引。
- 及时清理过时内容；日志有版本记录，不必担心内容遗失。
