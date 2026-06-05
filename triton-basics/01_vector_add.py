import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(input1, 
               input2,
               output,
               n,
               BLOCK_SIZE: tl.constexpr):
    pid_x = tl.program_id(axis=0)
    offsets = (pid_x * BLOCK_SIZE) + tl.arange(0, BLOCK_SIZE) 
    mask = offsets < n

    a = tl.load(input1 + offsets, mask=mask)
    b = tl.load(input2 + offsets, mask=mask)

    result = a + b

    tl.store(output + offsets, result, mask=mask)



def add(a, b):
    #
    out = torch.empty_like(a)
    n = out.numel()
    BLOCK_SIZE = 4
    grid = lambda meta: (triton.cdiv(n, meta['BLOCK_SIZE']), )
    add_kernel[grid](a, b, out, n, BLOCK_SIZE)
    torch.cuda.synchronize()
    return out


def main():
    shape = (16,)
    a = torch.rand(shape, device='cuda')
    b = torch.rand(shape, device='cuda')
    c = add(a, b)
    print(f'input a: {a}')
    print(f'\ninput b: {b}')
    print(f'\na + b = {c}')

if __name__ == '__main__':
    torch.manual_seed(0)
    main()


