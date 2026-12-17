# VIEW: design before implementation (revision 2)

| Item | Value |
|---|---|
| Status | Steps 1 to 4 of §6 are **done**. 89 unit tests, 96 bytecode tests, 23 gap, 25 stress: **233 passed, 0 failed**. Every edge case except E12 is implemented (see §5.3). Step 5 (E12 overlap) is next. |
| Date | 2026-12-17 (revision 2, steps 1 to 4 done) |
| Owner | Syed Zohaib Shah |
| Replaces | Revision 1 of this file (same date). Revision 1 was wrong on one key fact. See §1. |

This document answers four questions:

1. What problem does `VIEW` solve?
2. What is the design, and why this design?
3. Which file changes at each layer, and how?
4. Which edge cases exist, and how does each fail safely?

---

## 0. Decisions in one table

Read this table first. The rest of the document gives the reasons.

| # | Decision | Chosen |
|---|---|---|
| 1 | What is a view? | **A full handle.** It has its own emunpu tensor id. It is valid in every instruction, `LAUNCH` included. |
| 2 | How does emunpu see a view? | A **second descriptor** in emunpu's public descriptor table. Its `offset` points inside the base tensor. |
| 3 | Bytecode encoding | **New instructions** (`VIEW`, `VIEW_MOVE`). The `LAUNCH` format does not change. |
| 4 | View of a view | **Flatten** at creation. A view always points at a real buffer. |
| 5 | `FREE` of a view | **Legal.** It removes the descriptor. It never frees memory. |
| 6 | `FREE` of a base that has live views | **Error.** |
| 7 | Rebind a view to a new place | **Yes, but only the offset.** `VIEW_MOVE` keeps the base and the length. |
| 8 | Arithmetic for offsets | **Add `ADD reg value`.** The VM has no way to compute an offset today. |
| 9 | Output overlaps an input in one `LAUNCH` | **Error**, unless the kernel says that in-place is safe. |
| 10 | Format version | **`.version 2`.** The runtime accepts versions 1 and 2. |
| 11 | `COPY_D2D` | **Not now.** A kernel can write straight into a view. Add it only when a real case needs it. |
| 12 | Offset parameters on `upload` / `download` | **Not needed.** A view has its own descriptor, so the existing calls work. |

---

## 1. Correction to revision 1

Revision 1 said: "No aliasing API exists. So a view cannot be a `LAUNCH` operand."

The first sentence is true. **The conclusion is false.**

`emunpu_global_mem_t` is a **public struct** in `include/emunpu/global_mem.h`. Its descriptor table `descs[]` is a plain array. `emunpu_device_global_mem(device)` gives a pointer to it. So the HAL can add a descriptor by hand, with an `offset` inside another tensor.

I read every use of the table in emunpu. The facts:

| Fact | Source | Consequence |
|---|---|---|
| A kernel turns a tensor id into memory with `emunpu_resolve()`. It reads only `d->offset` and `d->dtype`. | `src/device.c:341` | A kernel reads a hand-made descriptor correctly. |
| Upload and download check `byte_count > d->size`, then `memcpy`. Nothing more. | `src/device.c:297` | Upload into a view works. The size check protects the view. |
| Only `src/global_mem.c` reads or writes `descs[]`. | grep | No other code is surprised by an extra descriptor. |
| The allocator uses a free list and a watermark. It never reads `descs[]`. | `global_mem.c:107` | A view descriptor does not disturb allocation. |
| Kernels run at once. The HAL passes `stream = nullptr`. | `device.c:939` | A descriptor only has to exist for the duration of one call. |

**Result:** a view can be a real tensor id. Every kernel accepts it. No change to emunpu source is necessary.

Revision 1 also said per-head slicing "needs no runtime change". That was wrong too. One buffer that holds all heads still needs a view to give head *h* to a kernel. §3.2 explains.

---

## 2. The problem

The bytecode addresses only **whole buffers**. That causes two problems in the Llama-3 path.

### 2.1 Per-head weights (problem today)

Each attention head needs its own part of `W_q`, `W_k`, `W_v`, `W_o`. A kernel cannot take "part of a buffer". So the generator cuts each weight into one buffer per head, on the host.

| Model | Input slots today |
|---|---|
| Our down-sized model (2 layers, 2 heads) | 32 |
| The notebook model | 256 (weights alone) |
| Llama-3-8B (32 layers, 32 heads) | more than 4000 |

The host cut is correct. It does not scale, and it makes the compiler emit a layout that only our runtime wants.

### 2.2 KV cache (blocked today)

At each generation step, the model makes one new row of `K` and one of `V`. That row must go into **row `pos`** of a larger cache buffer.

```
K_cache  [max_seq, head_dim]     allocated once
k_new    [1, head_dim]           made by a LAUNCH at each step
                                 must land at row pos
```

No instruction can write into the middle of a buffer. So the KV cache cannot be written today.

The fix costs no memory. It costs **one descriptor entry** of 1024 (§5.1).

---

## 3. The design

### 3.1 What a view is

A view is a **handle** that names a contiguous byte range of a real buffer.

**In one sentence:** a view allocates **no memory**. It adds one record to
emunpu's descriptor table. That record names a byte range of a buffer that
already exists. A view **reads and writes** that range. Writing is the reason
it exists (§3.3).

| | Buffer handle | View handle |
|---|---|---|
| Made by | `ALLOC size` | `VIEW base offset length` |
| Owns memory | Yes | **No** |
| Takes memory from the arena | **Yes** (`emunpu_arena_carve`) | **No. None.** |
| Adds a record to `descs[]` | Yes | Yes |
| Reads the range | Yes | Yes |
| **Writes the range** | Yes | **Yes** |
| Has its own emunpu tensor id | Yes | **Yes** (a hand-made descriptor) |
| `descriptor.offset` | Where the allocator put it | `base.offset + offset` |
| `descriptor.size` | `size` | `length` |
| Valid in `LAUNCH`, `COPY_H2D`, `COPY_D2H` | Yes | **Yes** |
| `FREE` does | Releases the memory | Removes the descriptor only |

**At the use site, the two are the same.** No instruction asks "is this a view?". This is the main lesson from IREE (§8). It removes a whole class of edge cases.

### 3.2 Why a view only names a contiguous range

A view has one `offset` and one `length`. It cannot skip bytes.

This matters for per-head weights. `W_q` is `[dim, n_heads * head_dim]`, row-major. Head 0 owns columns 0 to `head_dim - 1`:

```
row 0:  [ h0 h0 | h1 h1 ]      head 0 = bytes 0..7
row 1:  [ h0 h0 | h1 h1 ]      head 0 = bytes 16..23
...                            -> 8 separate pieces, not one range
```

**So a view alone does not solve per-head slicing.** It needs a layout change in the generator:

| Weight | Layout today | Layout with views | Per-head part |
|---|---|---|---|
| `W_q`, `W_k`, `W_v` | `[dim, n_heads*hd]` | **Head-major** `[n_heads, dim, hd]` | One contiguous block of `dim*hd` floats |
| `W_o` | `[n_heads*hd, dim]` | **No change** | Already contiguous: rows `h*hd` to `(h+1)*hd - 1` |

In NumPy, the head-major layout is `W.reshape(dim, n_heads, hd).transpose(1, 0, 2)`.

This is a one-time reorder at weight export. It costs nothing at run time. Real inference engines do the same.

With views plus head-major weights:

| Model | Input slots |
|---|---|
| Our down-sized model | 32 → **24** |
| Llama-3-8B | → about 290 (9 per layer) |

### 3.3 Why the KV cache needs only a write view

Reading the cache does **not** need a view. The valid rows are `0` to `pos`. That is a **prefix**, and a prefix starts at offset 0.

So pass the whole cache to the kernel, and pass the row count as a scalar. `LAUNCH` scalars already accept `@N` (`vm_core.cpp:326`).

```
LAUNCH 12 3 q K_cache scores 5 1 4 @1 1 0    // N = @1 = pos + 1 rows
```

This is safe because `requireElements` checks a **lower bound**: "the buffer has at least `K*N` floats". A large cache passes for any `N <= max_seq`.

**Keep that property.** If someone changes `requireElements` to an exact-size check, the KV read breaks.

Writing the cache **does** need a view: row `pos` starts at `pos * row_bytes`, not at 0. The `LAUNCH` that makes `k_new` writes its output straight into a view of that row. No copy is necessary.

### 3.4 Why `VIEW_MOVE` (decision 7)

The write row moves at every step. There are three ways to follow it:

| Option | How | Good | Bad |
|---|---|---|---|
| **A. New view at each step** | `VIEW`, write, `FREE` | Simple. Handles never change meaning. | The VM handle table grows by one entry per view, forever. Llama-3-8B: 32 layers × 8 KV heads × 2 × 2048 tokens = about 1 million dead entries (about 28 MB). |
| **B. Full rebind** | `VIEW` into an existing handle, any base, any length | No growth | A handle can change base and size. A stale handle reads a different tensor with no error. |
| **C. Move the offset only** | `VIEW_MOVE view new_offset`. Base and length stay fixed. | No growth. One descriptor for the whole run. A moved view stays inside the same buffer, with the same size. | A handle means a different row after a move. This is intended, like a pointer increment. |

**Chosen: C.** It is the smallest change that fixes the growth. It keeps the dangerous part of B (a change of base or size) impossible.

The same instruction also steps through heads in a loop. One view of `W_q` moves by one head block at each iteration. This keeps the number of descriptors small (see E16).

### 3.5 Why `ADD` (decision 8)

The VM has `SET`, `INC`, `DEC`. It has no way to add 16 to a register. So it cannot compute `pos * row_bytes`.

Add one instruction: `ADD reg value`. The value may be `@N`. The generator keeps a byte-offset register and adds the row size at each step. Do not add `MUL` until a case needs it.

### 3.6 Why not offsets on every operand (decision 3)

IREE puts `(buffer, offset, length)` on every kernel binding. I recommended this in the previous chat answer. **I now reject it for our runtime.**

| | **A. `VIEW` instruction (chosen)** | B. Offset and length on every operand |
|---|---|---|
| `LAUNCH` format | No change | Every buffer operand becomes 3 numbers |
| Existing bytecode files and generator | Keep working | All must change |
| emunpu mapping | One descriptor per view, made once | emunpu kernels take tensor ids, not addresses. The HAL must make and remove a temporary descriptor **per operand, per launch**. |
| Edge cases | One place (`VIEW`) checks range and alignment | Every `LAUNCH` checks them for every operand |
| Fits IREE? | Yes: IREE's `iree_hal_buffer_subspan()` also returns a new buffer handle | Yes: IREE's bindings |

IREE uses B because its kernels take raw pointers. emunpu kernels take tensor ids. A matches the device. B fights it.

### 3.7 The new instructions

| Opcode | Arguments | Meaning |
|---|---|---|
| `VIEW` | `base offset length` | Make a new handle for bytes `[offset, offset+length)` of `base`. The new handle is the next handle number, the same rule as `ALLOC`. |
| `VIEW_MOVE` | `view offset` | Move `view` to `offset` **bytes from the start of its base**. The base and the length do not change. The offset is absolute within the base, not a step: two identical `VIEW_MOVE` lines leave the view in the same place. See §6d. |
| `ADD` | `reg value` | `reg = reg + value`. |

All arguments of `VIEW` and `VIEW_MOVE` are VALUE operands, so `@N` is valid. All offsets and lengths are in **bytes**, the same unit as `ALLOC`.

### 3.8 A sketch in bytecode

Small numbers: `dim = 8`, `head_dim = 4`, `max_seq = 32`. One row of the cache = 4 floats = 16 bytes. Handle numbers are symbolic.

**Per-head weights (once, at the start):**

```
COPY_H2D wq slot_wq 256      // all heads, head-major [2, 8, 4]
VIEW wq 0   128              // wq_h0
VIEW wq 128 128              // wq_h1
```

**KV cache write and read (one layer, one head, one decode step):**

```
ALLOC 512                    // K_cache [32, 4]
VIEW K_cache 0 16            // k_row: one row, at row 0
SET 0 0                      // r0 = byte offset of row pos
SET 1 1                      // r1 = pos + 1 = number of valid rows

step:
VIEW_MOVE k_row @0                               // k_row -> row pos
LAUNCH 14 3 x_norm wk_h k_row 8 1 8 4 0 0 0 0 0  // k_new lands in the cache
LAUNCH 12 3 q K_cache scores 5 1 4 @1 1 0        // q . K_cache[0:pos+1]^T
LAUNCH 5 2 scores weights 3 1 @1 0               // softmax over pos+1 values
...
ADD 0 16                     // next row
INC 1
...
```

At decode time (one new token), no mask is necessary. The new token may see every earlier token.

---

## 4. Layer by layer: where and what

Do the layers in the order of §6, not in this order. This section is a map.

### Layer 1 — `bytecode.cpp`

- **Where:** opcode parsing.
- **What:** probably nothing. The parser reads a name and a list of arguments.
- **Check:** look for a hard-coded opcode list. If one exists, add `VIEW`, `VIEW_MOVE`, `ADD`.

### Layer 2 — `verifier.cpp`

- **Where:** the operand table at line 8.
- **What:** three rows.

```cpp
{"VIEW",      {OperandKind::VALUE, OperandKind::VALUE, OperandKind::VALUE}, false, 3},
{"VIEW_MOVE", {OperandKind::VALUE, OperandKind::VALUE},                     false, 2},
{"ADD",       {OperandKind::REG_ID, OperandKind::VALUE},                    false, 2},
```

- **Also:** reject these three opcodes in a `.version 1` file.
- **Do not** check `offset + length <= size(base)` here. With `@N`, the value is unknown until run time.

| Check | Verifier | VM (run time) |
|---|---|---|
| Arity and operand kinds | Yes | — |
| A literal offset or length is negative | Yes | Yes (for `@N`) |
| Opcode is valid for the file's version | Yes | — |
| Range, alignment, base is live | — | Yes |

### Layer 3 — `vm_core.h`

- **Where:** `struct BufferSlot`.
- **What:** three fields.

```cpp
struct BufferSlot {
    int     size;        // bytes this handle names (view: its length)
    bool    live;
    int     alloc_line;
    int     base;        // -1 = real buffer; else the REAL buffer it views
    int64_t offset;      // byte offset in base; 0 for a real buffer
    int     view_count;  // live views of this buffer; 0 for a view
};
```

- `base` always names a **real** buffer, never a view (decision 4). So no code walks a chain.
- Keep a separate `live_view_count`. Do not add views to `live_buffer_count`. A view uses no device memory.

### Layer 4 — `vm_core.cpp`

**4a. `VIEW base offset length`**

1. Resolve the three values (`@N` is valid).
2. Check E1 to E6 (§5).
3. If `base` is a view: set `offset += buffers[base].offset` and `base = buffers[base].base`. This is the flatten step.
4. Call `device->createView(base, offset, length, line, handle)`.
5. Check that `handle == buffers.size()`. `ALLOC` already does this check.
6. Append the slot. Increment `buffers[base].view_count`.

**4b. `VIEW_MOVE view offset`**

1. Check that `view` is a live view (E11).
2. Check the new range against the base (E3, E4).
3. Call `device->moveView(view, offset, line)`.
4. Only after success, update `buffers[view].offset`. A failed move leaves the old offset (E10).

**4c. `FREE`**

- On a view: call `device->free`, set `live = false`, decrement the base's `view_count`.
- On a buffer with `view_count > 0`: error (E7).

**4d. `ADD reg value`**

- Use an overflow check, the same way `INC` should. Registers are `int`.

**4e. Leak handling at `EOF` (`handleLiveBuffers`)**

- `STRICT`: report live views and live buffers in separate lines.
- `WARN_AND_FREE`: free **all views first**, then the buffers. In the other order, the first buffer `FREE` fails on E7.

**4f. `LAUNCH`, `COPY_H2D`, `COPY_D2H`**

- No change. A view passes `checkBuffer` like a buffer. Its `size` is its length, so the existing size checks are already correct.

### Layer 5 — `hal/device.h`

Two new methods. `free` handles both kinds of handle.

```cpp
// Make a handle for [offset, offset+length) of base. base is a real buffer.
virtual Error createView(DeviceHandle base, int64_t offset, int64_t length,
                         int line, DeviceHandle& out_handle) = 0;

// Move a view to a new offset in the same base. The length does not change.
virtual Error moveView(DeviceHandle view, int64_t offset, int line) = 0;
```

- Use `int64_t`. Offsets in Llama-3 weights can be more than 2 GB (decision D10 in the contract).
- `createView` follows the handle contract: the next number, never reused.
- **`cuda_device`** must implement both. A view there is `base_pointer + offset` in the handle table. It cannot be tested on this Mac, but it must compile.

### Layer 6 — `hal/emunpu_device.cpp` (the risk is here)

**6a. `TensorSlot` gets two fields**

```cpp
struct TensorSlot {
    emunpu_tensor_id_t real_id;
    bool    freed;
    int64_t bytes;      // view: its length
    bool    is_view;    // true: real_id is a hand-made descriptor
    int     base;       // -1, or the base handle
};
```

**6b. Two private helpers.** Put all emunpu-internal knowledge in these two functions and nowhere else.

```cpp
Error registerAlias(DeviceHandle base, int64_t offset, int64_t length,
                    emunpu_tensor_id_t& out_id, int line);
Error unregisterAlias(emunpu_tensor_id_t id, int line);
```

Hints for `registerAlias`. Write the body yourself.

- Get the table with `emunpu_device_global_mem(emu_device)`.
- Look up the base descriptor with `emunpu_global_mem_lookup`.
- Check `desc_count < IREE_EMUNPU_MAX_TENSORS` first (E16).
- Copy the shape of `emunpu_global_mem_alloc` (`global_mem.c:128`). Which fields must you set? Which must you copy from the base?
- What value must `id` get, so that it never equals a real tensor id?

Hints for `unregisterAlias`.

- Read `emunpu_global_mem_free` (`global_mem.c:160`). It does two things. Which one must you **not** do for a view?
- How does it remove an entry from the middle of the array?

**6b-1. The emunpu data structures these functions touch**

Three structures matter. Nothing else in emunpu is involved.

**1. The arena.** emunpu owns one big block of host memory. Every tensor lives
somewhere inside it. The block is `gm->arena`, a plain `uint8_t*`.

```
arena:  [ ......... one contiguous block of bytes ......... ]
         ^0        ^64            ^192                    ^capacity
```

**2. The descriptor.** A tensor is **not** memory. It is a small record that
says where its memory is. `emunpu_tensor_desc_t`, in
`include/emunpu/global_mem.h:36`:

| Field | Meaning | Who reads it |
|---|---|---|
| `id` | The tensor id the HAL passes to every call | `lookup` |
| `dtype` | fp32, fp16, i8 ... | Kernels, through `emunpu_resolve` |
| `rank`, `shape[4]` | Book-keeping only | **Nobody.** Verified by grep: no kernel reads them. |
| `offset` | **Byte position in the arena.** The important field. | Kernels, through `emunpu_resolve` |
| `size` | Byte length | `upload`, `download` |
| `name[32]` | Debug label | Nobody |

**3. The descriptor table.** `emunpu_global_mem_t`, in the same header, holds
the arena plus a **fixed array** of descriptors:

```c
emunpu_tensor_desc_t descs[IREE_EMUNPU_MAX_TENSORS];  // 1024 entries
uint32_t             desc_count;                      // how many are used
emunpu_tensor_id_t   next_id;                         // the next id to give out
emunpu_free_block_t  free_blocks[...];                // the allocator's free list
```

The whole struct is **public**. That is the fact the design depends on.

**How the three fit together.** A tensor id is a lookup key, not an address:

```
tensor id  --lookup-->  descs[i]  --.offset-->  arena + offset  =  the memory
```

`emunpu_resolve` (`src/device.c:341`) is the only thing a kernel uses. It reads
`offset` and `dtype`, and nothing else. **So a descriptor written by hand is
indistinguishable from one the allocator made.**

**What a normal `ALLOC` does.** Two separate actions:

1. `emunpu_arena_carve` takes a free range and returns its offset. **Memory.**
2. A descriptor is appended to `descs[]`, pointing at that offset. **Book-keeping.**

**What a view does.** Only action 2. It reuses the base's memory, so it must
never do action 1 — or action 1's opposite.

```
                 arena
base tensor:  [ A A A A B B C C ]
               ^offset=64
                        ^ a view at base.offset + 8

descs[0]: { id=1, offset=64, size=32 }   <- the base, made by ALLOC
descs[1]: { id=2, offset=72, size=8  }   <- the view, written by hand
                       ^^^^ the SAME memory, named twice
```

**6b-2. The three functions, and how two of them differ**

Students often ask why `registerAlias` and `createView` both exist, since they
look similar. They work at **different layers**:

| | `registerAlias` | `createView` |
|---|---|---|
| Layer | Talks to **emunpu** | Talks to the **HAL's own table** |
| Knows about | `descs[]`, `offset`, `desc_count` | `buffer_table`, handles, alignment |
| Returns | A `emunpu_tensor_id_t` | A `DeviceHandle` (an index, 0, 1, 2 ...) |
| Who calls it | Only `createView` | The VM |
| If emunpu adds a real alias call | **Replace this body.** Nothing else changes. | Unchanged |

Put it simply:

- **`registerAlias`** = "emunpu, here is a new tensor id for memory you already
  have."
- **`createView`** = "VM, here is a new handle. I checked it is legal first."
- **`unregisterAlias`** = "emunpu, forget this tensor id. **Keep the memory.**"

The split exists so that **all emunpu-internal knowledge sits in two small
functions**. If Logic Silicon ever adds `emunpu_tensor_alias()`, only those two
bodies change.

**6b-3. `registerAlias`, line by line**

```cpp
Error emunpuDevice::registerAlias(DeviceHandle base, int64_t offset, int64_t length,
                                  emunpu_tensor_id_t& out_id, int line){
```
`out_id` is an **output parameter**. The function returns an `Error`, so the new
id travels out through the reference. This is the same shape as `allocate`.

```cpp
    emunpu_global_mem_t* gm = emunpu_device_global_mem(emu_device);
    if(gm == nullptr) return makeError("device global memory unavailable", line);
```
Get the descriptor table out of the device. `emunpu_device_global_mem` returns
`&device->gm`, so it is null only when the device is null.

```cpp
    const emunpu_tensor_desc_t* base_desc =
        emunpu_global_mem_lookup(gm, buffer_table[base].real_id);
    if(base_desc == nullptr) return makeError("base tensor not found", line);
```
Turn the base's **handle** into its **descriptor**. Two steps, because a handle
is ours and an id is emunpu's: `handle -> buffer_table[handle].real_id -> descs[i]`.
You need the descriptor for one number: `base_desc->offset`, the base's position
in the arena.

```cpp
    if(gm->desc_count >= IREE_EMUNPU_MAX_TENSORS){
        return makeError("emunpu descriptor table is full ...", line);
    }
```
**Check before writing.** `descs[]` is a fixed C array of 1024. The next line
writes at `descs[desc_count]`. Without this check, entry 1024 writes past the
end of the array and corrupts whatever follows it in the struct — the free list.
That is a silent memory bug, not a crash.

```cpp
    emunpu_tensor_desc_t* d = &gm->descs[gm->desc_count++];
    std::memset(d, 0, sizeof(*d));
```
Take the next free slot and advance the counter in one step (`++` after the
read). `memset` clears it, because the array is reused: that slot may hold an
old descriptor, and `name[32]` would keep stale text. `emunpu_global_mem_alloc`
does exactly the same (`global_mem.c:129`).

```cpp
    d->id = gm->next_id++;
```
**The id.** Take it from emunpu's own counter, so a view id can never collide
with a real tensor id — now or in future. A home-made scheme (negative numbers,
`base_id + 1000`) would eventually collide with an id the allocator hands out,
and then `lookup` would return the wrong tensor.

```cpp
    d->dtype = base_desc->dtype;
```
**Copy** from the base. A view is a window on the base's bytes, so it must read
them with the base's type. Hard-coding fp32 would break when typed `ALLOC`
arrives.

```cpp
    d->rank     = 1;
    d->shape[0] = (uint32_t)(length / (int64_t)sizeof(float));
```
Book-keeping only. **No kernel reads `rank` or `shape`** (verified by grep).
They are set for consistency with `allocate`, which also uses rank 1.

```cpp
    d->offset = base_desc->offset + (uint64_t)offset;
```
**This is the whole trick.** The view's position in the arena is the base's
position plus the requested offset. The argument `offset` is relative to the
base; `d->offset` is absolute within the arena. Mixing those two up is the
easiest mistake to make here.

```cpp
    d->size = (uint64_t)length;
```
The **view's** length, not the base's. This is what makes `upload` and
`download` refuse to write past the view's window: they check
`byte_count > d->size`.

```cpp
    out_id = d->id;
    return ok();
}
```
No memory was taken. No allocator call was made. Only one record was written.

**6b-4. `unregisterAlias`, line by line**

```cpp
    for(uint32_t i = 0; i < gm->desc_count; ++i){
        if(gm->descs[i].id == id){
            gm->descs[i] = gm->descs[--gm->desc_count];
            return ok();
        }
    }
    return makeError("view descriptor not found", line);
```

One line does the work: `descs[i] = descs[--desc_count]`. It moves the **last**
entry into the hole and shrinks the count. Order does not matter in this array,
so this is cheaper than shifting everything down. `emunpu_global_mem_free` uses
the identical line (`global_mem.c:166`).

**What is deliberately missing.** `emunpu_global_mem_free` does **two** things:

```c
emunpu_arena_release(gm, gm->descs[idx].offset, gm->descs[idx].size);  // 1. memory
gm->descs[idx] = gm->descs[--gm->desc_count];                          // 2. record
```

A view must do **only step 2**. Step 1 would hand the view's range — which is
part of the **base's** memory — to the free list. The next `ALLOC` would then
be given memory that is still in use, and overwrite it. Nothing reports an
error. §6.1 proves this by sabotage.

**6b-5. `createView`, and what it adds**

`createView` is the **safety and book-keeping** layer. It does four things
`registerAlias` does not:

1. **Flattens.** If `base` is itself a view, add that view's offset and switch
   to its base. After this, `base` is always a real buffer, so no code ever
   walks a chain (decision 4).
2. **Checks alignment.** `offset` and `length` must be multiples of 4, or a
   view would start in the middle of a float.
3. **Checks the range** with `int64_t`. `offset + length` must fit inside
   `buffer_table[base].bytes`. Two `int` values would overflow here and the
   check would pass wrongly.
4. **Appends to `buffer_table`** and returns the handle, following the same
   append-only contract as `allocate`.

**Order matters.** Every check runs **before** `registerAlias`. Otherwise a
rejected view leaves a dead descriptor in emunpu's table, and the 1024 limit
is reached sooner each run.

**6b-6. Flattening, explained in full**

This is the part students find hardest. Read it slowly. The idea is simple,
but two different things are called "offset", and that is what confuses people.

**Two kinds of offset.** Keep them apart in your head:

| Name | Measured from | Lives in | Example |
|---|---|---|---|
| **Relative offset** | The start of the **base handle** | The `VIEW` argument, `buffer_table[].offset` | "8 bytes into `outer`" |
| **Absolute offset** | The start of the **arena** | `descs[].offset` | "72 bytes into emunpu's memory block" |

A kernel needs the **absolute** offset. The bytecode gives you a **relative**
one. Flattening is the step that converts the second into the first.

**The example.** A 32-byte buffer, a view of it, and a view of that view:

```
ALLOC 32            -> handle 0, arena offset 64
VIEW 0  8  24       -> handle 1, "8 bytes into handle 0"
VIEW 1  8   8       -> handle 2, "8 bytes into handle 1"
```

Where does handle 2 really start? Add the relative offsets along the chain,
then add the base's absolute offset:

```
arena:  [ ................................................ ]
         ^0                      ^64 = base starts here
                                  |<-8->| handle 1 starts at 72
                                         |<-8->| handle 2 starts at 80

absolute(handle 2) = 64  +  8  +  8  =  80
                     ^base  ^h1   ^h2
```

**Why the code already gets the right answer.** Look at `registerAlias`:

```cpp
d->offset = base_desc->offset + (uint64_t)offset;
```

It reads `base_desc->offset`, which is the base's **descriptor**. A descriptor
always holds an **absolute** offset. When the base handle is handle 1, its
descriptor already says 72. So `72 + 8 = 80`. Correct.

**The arithmetic flattens itself.** That is why
`test_view_of_a_view_flattens` passes even with no flatten code.

**So what is actually broken?** Not the data. The **book-keeping**.

```cpp
buffer_table.push_back({view_id, false, length, true, base});
//                                                     ^^^^
//                              `base` is still handle 1, which is a VIEW
```

Decision 4 says: *a view always points at a real buffer*. Here handle 2 points
at handle 1, which is a view. The invariant is broken, and no test notices.

**Why the invariant matters.** Three later features read `base`, and each one
assumes it names a real buffer:

| Feature | What it does with `base` | What breaks without the flatten |
|---|---|---|
| E7: `FREE` of a base with live views | Increments `buffers[base].view_count` | The count lands on handle 1, not handle 0. `FREE 0` then sees `view_count == 0` and succeeds. Handle 0's memory goes away while handle 2 still points into it. |
| `VIEW_MOVE` (step 4) | Checks the new range against `buffers[base].bytes` | Compares against the view's 24 bytes, not the buffer's 32. The wrong limit. |
| Overlap check (step 5) | Compares the real buffer of two operands | Two handles with the same memory look different, so the check misses a real overlap. |

Each of those is silent. No crash, no message, a wrong answer later.

**The fix, in words.** Before you store the slot, walk one step up:

```
if the base handle is itself a view:
    offset = offset + that view's own relative offset
    base   = that view's base
```

One step is enough — never a loop. Because every view was flattened when it was
made, a view's `base` is always real. So one step always reaches a real buffer.
This is exactly why decision 4 was chosen: a chain can never form, so no code
has to walk one.

After the fix, handle 2 stores `base = 0, offset = 16`. Both are now measured
from the **real** buffer, so every later feature reads a true value.

**The lesson.** The data was right by accident, because the descriptor already
held an absolute number. The *handle table* was wrong, and nothing read it yet.
A passing test proves only what it checks. Write the invariant down, then check
the invariant, not only the output bytes.

**6c. The rule that protects memory**

> **Never call `emunpu_device_free` on a view id.**

It calls `emunpu_arena_release(offset, size)`. For a view, that gives **part of the base's memory** back to the free list. The next `ALLOC` then overwrites live data. Nothing reports an error. Put the `is_view` branch at the top of `free`.

**6d. `moveView`, explained in full**

`VIEW_MOVE` slides a window along its base. The base and the length never
change. Only the position changes.

**The question everybody asks first.** The `offset` in `VIEW_MOVE view offset`
is measured from **the start of the base buffer**. It is **not** an arena
address, and it is **not** added to where the view sits now.

| | What it means | Example |
|---|---|---|
| **Right** | "Put the window 32 bytes into the base." | `VIEW_MOVE k_row 32` -> row 2 of a 16-byte-row cache |
| Wrong | "Move the window 32 bytes further along." | A move is **absolute within the base**, not a step |
| Wrong | "Put the window at arena byte 32." | The bytecode never sees arena addresses |

So two `VIEW_MOVE k_row 32` in a row leave the view in the same place. The
register pattern in §3.8 works because `ADD 0 16` grows the **register**, and
the register holds the offset from the start of the base.

**6d-1. The worked example**

Take a KV cache of 4 rows, each row 4 floats = 16 bytes.

```
ALLOC 64              -> handle 0, the cache. The allocator puts it at arena 64.
VIEW 0 0 16           -> handle 1, "k_row". One row, at row 0.
```

Two records now exist. Note that they hold **different numbers**:

```
buffer_table[1] = { real_id=2, bytes=16, is_view=true, base=0, offset=0  }
                                                                 ^ relative to handle 0

descs[1]        = { id=2, size=16, offset=64 }
                                     ^ absolute, in the arena
```

Now move the window to row 2:

```
VIEW_MOVE 1 32        // 32 = 2 rows * 16 bytes
```

The picture:

```
arena:   [ ........................................................ ]
          ^0                    ^64 = the base (handle 0) starts here
                                 |
                                 |<--- the base, 64 bytes ---------->|
                                 | row0  | row1  | row2  | row3  |
                                 ^64     ^80     ^96     ^112
                                                 ^^^^
                                                 the view must land here

new absolute = base_desc->offset  +  new relative offset
             = 64                 +  32
             = 96
```

After the move:

```
buffer_table[1].offset = 32      // relative: "32 bytes into handle 0"
descs[1].offset        = 96      // absolute: "arena byte 96"
descs[1].size          = 16      // UNCHANGED. The window never resizes.
```

**The two numbers are both correct and both necessary.** They answer different
questions:

| Record | Holds | Answers | Who reads it |
|---|---|---|---|
| `buffer_table[view].offset` | **relative** (32) | "Where in the base?" | The HAL's own range checks. The VM's copy of it. |
| `descs[view].offset` | **absolute** (96) | "Where in the arena?" | emunpu kernels, through `emunpu_resolve` |

Store the arena number in `buffer_table` and the range check breaks: `96 + 16`
is past a 64-byte base, so a legal move looks illegal. Store the relative
number in `descs[]` and the kernel writes at arena byte 32 — inside some other
buffer. Both mistakes are silent.

**6d-2. What `emunpu_global_mem_lookup` does**

```c
const emunpu_tensor_desc_t* emunpu_global_mem_lookup(
    const emunpu_global_mem_t* gm, emunpu_tensor_id_t id);
```

It turns a **tensor id** into a pointer to that tensor's **descriptor**. It
searches `descs[]` for the entry whose `id` matches, and returns its address.
It returns `NULL` if no entry matches. It reads memory; it never changes
anything.

Remember the chain from §6b-1:

```
tensor id  --lookup-->  descs[i]  --.offset-->  arena + offset  =  the memory
           ^^^^^^^^^^
           this function is only this one arrow
```

`moveView` calls it for **one number**: `base_desc->offset`, which is where the
base starts in the arena. Without it the HAL cannot turn a relative offset into
an absolute one.

**Why the code does not use it to find the VIEW's descriptor.** Look at the
return type: `const`. `lookup` gives read-only access. `moveView` has to
**write** `d->offset`, so it scans `global_mem->descs[]` directly and keeps a
non-const pointer. `registerAlias` does the same thing for the same reason
(`&gm->descs[gm->desc_count++]`).

**6d-3. The two lines at the end of `moveView`**

```cpp
d->offset = base_desc->offset + (uint64_t)offset;   // absolute: 64 + 32 = 96
buffer_table[view].offset = offset;                  // relative: 32
```

Line 1 tells **emunpu** where the window now is. Every kernel, upload and
download reads this, through `emunpu_resolve`.

Line 2 tells **the HAL's own table** where the window now is. The next
`moveView` reads `bytes` and `base` from this slot, and the range check needs
the relative frame.

**Why they are the last two lines.** Every check runs above them. Once control
reaches here nothing can fail, so the two records are updated together and can
never disagree. That is E10: a rejected move must leave the view exactly as it
was. If a check sat between these two lines, a failure would update one record
and not the other — and the HAL would then believe something different from
emunpu, with no error anywhere.

Compare this with `createView`, which has the same rule for the same reason:
all checks first, then `registerAlias`, then `push_back`.

**6d-4. Why `base` needs no flattening here**

`buffer_table[view].base` is **already a real buffer**. `createView` flattened
it when the view was made (decision 4). So `moveView` does one lookup, never a
loop, and `base_desc->offset` is always a true arena position.

This is `VIEW_MOVE`'s easy case, not its hard one.

**6d-5. Streams (E19)**

This is safe only because kernels run at once (`stream = nullptr`). A move
changes where a live tensor id points. If streams are added later, a kernel
queued but not yet run would read the **new** offset and write the wrong row.
Synchronize the stream before a move or a view `FREE`.

**6e. `requireElements` and `upload` / `download`**

- No change. They read `buffer_table[h].bytes` and `real_id`. For a view, both are already the view's own values.

**6f. Overlap check in `dispatch` (decision 9)**

- Each handle now resolves to `(real buffer, offset, length)`. Two operands overlap if they have the same real buffer and their ranges intersect.
- Reject a `LAUNCH` where the output overlaps an input. Exception: the exact same range, for a kernel marked in-place-safe.
- This needs **the output position** of each kernel in `KERNEL_TABLE`. Today it is not stored. Open item O10 shows why it matters: `RMS_NORM` puts the output last, `LAYER_NORM` puts it second.

### Layer 7 — the contract and the generator

**`doc/bytecode-contract.md`**

- Add `VIEW`, `VIEW_MOVE`, `ADD` to the instruction table.
- Add `.version 2`.
- Add the rules R14 to R17 (from §5): range, alignment, `FREE` order, no overlap of output and input.

**`gen_bytecode.py`**

- Export `W_q`, `W_k`, `W_v` head-major.
- Upload each weight once. Make one view per head, or one view plus `VIEW_MOVE`.
- `main_llama.cpp` changes only in its slot list (32 → 24 names).

---

## 5. Edge cases

Each row says where the check is and what happens.

| # | Case | Where | Result |
|---|---|---|---|
| E1 | `offset < 0` | Verifier (literal), VM (`@N`) | Error |
| E2 | `length <= 0` | Verifier, VM | Error. Same rule as `ALLOC` (R1). |
| E3 | `offset + length > size(base)` | VM, at `VIEW` and `VIEW_MOVE` | Error. Give all three numbers. **Add in `int64_t`.** Two large `int` values overflow, and the check passes wrongly. |
| E4 | `offset` not a multiple of 4 | VM | Error. A view must not split a float. With typed `ALLOC` later: a multiple of the base's element size. |
| E5 | `length` not a multiple of 4 | VM | Error. Same reason. |
| E6 | `base` is freed or never existed | VM | Error. Use the existing liveness check. |
| E7 | `FREE` of a buffer with live views | VM | Error: "buffer 0 has 1 live view (handle 7, line 12). Free the views first." |
| E8 | `FREE` of a view | VM, then HAL | Legal. Removes the descriptor. **The HAL must not call `emunpu_device_free`** (§4, 6c). |
| E9 | View of a view | VM | Legal. Flattened at creation. The new view points at the real buffer. |
| E10 | `VIEW_MOVE` out of range | VM | Error. Check **before** the change. The view keeps its old offset. |
| E11 | `VIEW_MOVE` on a buffer or a freed view | VM | Error |
| E12 | `LAUNCH` output overlaps an input | HAL `dispatch` | Error, unless exact same range and the kernel is marked in-place-safe. A matmul whose output overlaps its input reads values it has already overwritten. |
| E13 | Two views overlap, not in one `LAUNCH` | — | Legal. Two heads can share a KV view (grouped-query attention needs this). |
| E14 | Copy size differs from the view's length | VM | Error. The existing R2 check reads `size`, which is the view's length. No new code. |
| E15 | Live views at `EOF` | VM | `STRICT`: error, listed apart from buffers. `WARN_AND_FREE`: free views first, then buffers. |
| E16 | emunpu descriptor table is full (1024 entries, buffers and views together) | HAL `registerAlias` | Error: "descriptor table full". Check the count **before** the write. |
| E17 | Handle table grows in a loop | VM | Use `VIEW_MOVE`, not a new `VIEW` per step. Also add `max_total_handles` to `RuntimeLimits`, so a bad loop fails clearly. |
| E18 | `ADD` overflows `int` | VM | Error |
| E19 | Streams are added later | HAL | `moveView` and view `FREE` must synchronize first. Write this as a comment next to `moveView` now. |
| E20 | A kernel reads past the end of a view | HAL `requireElements` | Error. It checks the view's own `bytes`. |
| E21 | A new emunpu version changes `emunpu_tensor_desc_t` | Unit test | All emunpu-internal code is in two helpers. One unit test (§6, step 2) fails at once. |

### 5.1 The limit to remember: 1024 descriptors

emunpu has a fixed table of `IREE_EMUNPU_MAX_TENSORS = 1024` entries. Buffers and views share it.

Llama-3-8B with one view per head per weight: 32 layers × (32 + 8 + 8 + 32) heads = 2560 views. **That does not fit.**

So the generator must not make all head views at the start. Use one of these:

| Pattern | Descriptors |
|---|---|
| One view per weight per layer, moved over the heads with `VIEW_MOVE` | 4 per layer, live only in that layer |
| Views made at the start of a layer, freed at its end | `n_heads × 4`, live only in that layer |

---

### 5.2 Which layer owns which check

The edge-case table above says "VM" or "HAL" for each row. That raises a fair
question: the HAL also checks range and alignment, so is the work done twice?

**Yes, and that is correct.** The two layers check for different reasons.

| Layer | Trusts its caller? | Why it checks |
|---|---|---|
| Verifier | — | Reads the file before the run. Catches what a literal can show. |
| VM | No. The bytecode is input. | Gives a good error, with a line number, and keeps its own table true. |
| HAL (`emunpuDevice`) | **No. It is a public class.** | Protects the device. A unit test calls it with no VM above it. |

**The rule to remember:** a layer that can be called directly must validate its
own arguments. `emunpuDevice` is called directly — by `unit_tests.cpp`, today.
So it cannot assume a VM checked anything.

**Where each check belongs:**

| Check | Verifier | VM | HAL | Why there |
|---|---|---|---|---|
| Arity, operand kinds | **Yes** | — | — | Only the verifier sees the opcode's shape. |
| Opcode valid for `.version` | **Yes** | — | — | Only the verifier reads the header. |
| Literal offset or length negative | **Yes** | Yes | Yes | Verifier catches it early, for free. The others cannot trust it, because `@N` is unknown until the run. |
| `offset % 4`, `length % 4` | — | Yes | **Yes** | The HAL owns the device's alignment rule. The VM repeats it to give a better message. |
| `offset + length <= size(base)` | — | Yes | **Yes** | Same. The HAL is the last line of defence. |
| `base` is live | — | Yes | **Yes** | Both tables track liveness. Each checks its own. |
| Flatten a view of a view | — | Yes | **Yes** | Both tables store `base`. Each must store a real buffer. |
| `view_count`, E7 (`FREE` of a base with views) | — | **Yes** | — | Only the VM has `view_count`. The HAL does not track it. |
| Leak policy at `EOF`, E15 | — | **Yes** | — | The HAL has no idea a run ended. |
| Descriptor table full, E16 | — | — | **Yes** | Only the HAL knows emunpu's 1024 limit. |
| `requireElements`, E20 | — | — | **Yes** | Only the HAL knows what each kernel reads. |
| Overlap of output and input, E12 | — | — | **Yes** | Needs `KERNEL_TABLE`, which only the HAL has. |

**Read the table this way.** A **bold Yes** marks the layer that *owns* the
rule — the one place to change it. A plain Yes marks a layer that repeats the
check to fail earlier, with a clearer message.

**What this means for step 3.** When you add `VIEW` to the VM, do **not** skip
the range and alignment checks because the HAL already has them. The VM needs
them for two reasons:

1. The VM's error message carries the bytecode line number. The HAL's does not
   know which instruction caused it.
2. The VM must not append a slot to `buffers` for a view the HAL rejected. It
   has to know before it calls down.

---

### 5.3 What is implemented (2026-12-17)

| Case | Where | State |
|---|---|---|
| E1 `offset < 0` | VM + HAL | Done |
| E2 `length <= 0` | VM + HAL | Done |
| E3 range past the end | VM + HAL | Done, `int64_t` maths |
| E4 offset alignment | VM + HAL | Done |
| E5 length alignment | VM + HAL | Done |
| E6 base freed or absent | VM + HAL | Done |
| E7 `FREE` a base with live views | VM | Done |
| E8 `FREE` a view | VM + HAL | Done |
| E9 view of a view | VM + HAL | Done, flattened in both tables |
| E13 two views overlap | — | Legal, no code |
| E14 copy size vs view length | VM | Done, by the existing R2 check |
| E15 leak sweep, views first | VM | Done, two passes |
| E16 descriptor table full | HAL | Done |
| E17 handle budget | VM | Done, one cap over buffers **and** views |
| E18 `ADD` overflow | VM | Done |
| E20 kernel reads past a view | HAL | Done, `requireElements` reads the view's own `bytes` |
| E21 emunpu struct changes | Unit test | Done |
| E10 `VIEW_MOVE` out of range | VM | Done, the old offset survives a rejected move |
| E11 `VIEW_MOVE` on a buffer or a freed view | VM | Done |
| E19 streams and `moveView` | HAL | Done, a comment records the rule. No stream exists yet. |
| **E12** `LAUNCH` output overlaps an input | HAL `dispatch` | **Step 5. The only one left.** |

**Why E12 waits.** With `ALLOC` alone, two handles never share bytes. Views break that, but only a loop that writes into a moving view makes the overlap likely. Do E12 beside `VIEW_MOVE`.

### 5.4 The handle budget (E17)

`VM::checkCaps` guards `ALLOC` and `VIEW` with **one** number:

```
live_buffer_count + live_view_count >= cap   ->  error
```

Buffers and views share the cap because emunpu holds both kinds in one `descs[]` table. Two separate caps would let a program reach `2 × cap` descriptors against a `cap`-sized table. The HAL (E16) would then report the fault instead of the VM, and the message would carry no line number.

`cap` is the stricter of `RuntimeLimits::MAX_LIVE_HANDLES` (4096) and `Device::limits().max_live_buffers` (emunpu: 1024). A device reporting 0 sets no limit.

`VIEW_MOVE` must **not** call `checkCaps`. It changes an offset; it adds no descriptor. That is the whole reason it exists (§3.4, option C).

### 5.5 What step 4 taught (2026-12-17)

Three findings worth keeping. Each cost real debugging time.

**1. The wrong descriptor, and why the first move hid it.** `moveView` read
`buffer_table[view].real_id` and called the result `base_desc`. So `base_desc`
and `d` were the **same record**, and every move added to where the view already
sat. Offsets compounded.

The **first** move was accidentally correct. A fresh view at relative offset 0
shares its base's absolute offset, so `d->offset + 32` and
`base_desc->offset + 32` give the same answer exactly once. A one-move test
passes. `test_vm_view_move_walks_rows_in_a_loop` makes four chained moves, and
it is the test that caught the bug.

**Lesson:** a move test with one move proves nothing. Chain at least three.

**2. The arena is not zeroed.** `global_mem.c:25` is `malloc`, not `calloc`.
Three move tests asserted `0` in the rows they never wrote, and passed only
because fresh OS pages arrive zeroed. That is luck. Those tests now copy a zero
buffer over the whole base first, so they check a value they wrote themselves.

**Lesson:** never assert on device memory you did not write.

**3. Two stale-binary cycles.** Twice a test looked broken when the code was
already correct, because the binary predated the last edit. Build first, then
run, then write the status.

**Lesson:** a test you have not run is a guess. Write status after the run.

---

---

## 6. Order of work

**Do the riskiest step first.** If the hand-made descriptor fails, find out on day 1, not after the VM work.

| # | Step | Test |
|---|---|---|
| 1 | **DONE.** `ADD` instruction | One test file: `SET`, `ADD`, a `COND_BR` on the result. One bad test for overflow. |
| 2 | **DONE.** HAL only: `createView`, `free` for views, `registerAlias`, `unregisterAlias` | Unit test in `unit_tests.cpp`, no bytecode: alloc a base, make a view at offset 16, upload through the view, download the **base**, check that only bytes 16 to 31 changed. Then run a `VEC_ADD` with the view as output. **This proves the whole approach.** |
| 3 | **DONE.** VM: `VIEW`, `BufferSlot` fields, `FREE` rules, leak order, handle budget | One good test, one bad test per case E1 to E9, E15 and E17 |
| 4 | **DONE.** `VIEW_MOVE` | 12 unit tests, 12 bytecode files. Write row 0, move, write row 1, download the base, check both rows. |
| 5 | Overlap check, E12 (needs the output position in `KERNEL_TABLE`) | Bad test for E12. **Do this with step 4, not after it:** views only overlap once one is written to in a loop. |
| 6 | Contract `.version 2`, version gate in the verifier | A version-1 file with `VIEW` fails |
| 7 | Generator: head-major weights and views | Run step 5 again. **The expected values must not change.** Same maths, new addressing. This is a strong test. |
| 8 | KV cache | Run 3 tokens two ways: one prefill pass of S=3, and 3 decode steps of S=1 with the cache. **The logits of the last token must match.** |

Commit each step alone. Step 2 is the go / no-go point.

---

## 7. Risks

| Risk | Size | Plan |
|---|---|---|
| The hand-made descriptor depends on emunpu's internal layout, not on a function | Medium | Keep it in two helpers. Test it in step 2. Ask Logic Silicon for `emunpu_tensor_alias(device, base, offset, bytes, &out_id)`. If they add it, replace the body of `registerAlias`. Nothing else changes. |
| Does writing into `descs[]` count as "changing emunpu"? | Low | No emunpu source changes. We use a public struct. Tell the supervisors in the next meeting, so it is a shared decision. |
| A later change makes `requireElements` check an exact size | Medium | Add a comment there: "lower bound on purpose: the KV read passes a full cache." Add a test that passes a large buffer. |
| Registers are 32-bit | Low now | Byte offsets above 2 GB do not fit. Our largest view target (one KV cache) is far smaller. The largest Llama-3 tensor (embedding) uses `GATHER`, not a view. Record it as a limit. |

---

## 8. How IREE does it, and what we copy

| IREE | Ours | Same? |
|---|---|---|
| `iree_hal_buffer_t` owns memory | `ALLOC` handle | Yes |
| `iree_hal_buffer_subspan()` returns a **new buffer handle** for a byte range | `VIEW` | Yes. This is our model. |
| A subspan is valid wherever a buffer is valid | A view is valid in every instruction | Yes (decision 1) |
| A subspan **retains** its parent. The parent memory lives until the last subspan is released. | `FREE` of a base with live views is an **error** | **No, on purpose.** Our bytecode has explicit `FREE`. A `FREE` in the wrong order is a compiler bug. An error shows the bug. A deferred free hides it. |
| Kernel bindings carry `(buffer, offset, length)` | Not adopted | IREE kernels take pointers. Ours take tensor ids (§3.6). |
| A **strided** slice is not a subspan. The compiler emits a copy kernel. | Head-major layout (§3.2) | Same principle: a view is contiguous only. |

---

## 9. What this does and does not solve

| Need | Solved? | How |
|---|---|---|
| KV cache write | **Yes** | `VIEW` + `VIEW_MOVE` + `ADD` |
| KV cache read | **Yes** (no view needed) | Whole cache + `@N` scalar |
| Per-head weights | **Yes**, with head-major export | Views per head (§3.2) |
| Grouped-query attention (Llama-3) | **Yes** | Several query heads use the same KV view (E13) |
| Splitting a fused QKV output | Only if laid out in 3 blocks | Same rule as §3.2 |
| RoPE | **No** | Needs a new kernel. See §6 of `llama-bytecode-explain.md`. |
| fp16 / int8 weights | **No** | Needs typed `ALLOC`. |
| Weight loading from a file | **No** | A separate feature. |
