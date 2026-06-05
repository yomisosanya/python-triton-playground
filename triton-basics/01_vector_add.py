import triton
import triton.language as tl

@triton.jit
def add_kernel(input1, 
               input2,
               output,
               n,
               BLOCK_SIZE: tl.constexpr):
    pid_x = tl.program_id(axis=0)
    offsets = (pid_x * BLOCK_SIZE) + tl.arange(BLOCK_SIZE) 
    mask = offsets < n

    a = tl.load(input1 + offsets, mask=mask)
    b = tl.load(input2 + offsets, mask=mask)

    result = a + b

    tl.store(output + offsets, result, mask=mask)
