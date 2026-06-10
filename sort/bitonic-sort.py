import triton
import triton.language as tl


@triton.jit
def sort_kernel(input,
                output,
                size,
                BLOCK_SIZE. tl.constexpr):
    pass