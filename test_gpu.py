import torch
import sys

def check_gpu_availability():
    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    
    if torch.cuda.is_available():
        print("CUDA version:", torch.version.cuda)
        print("Number of GPUs:", torch.cuda.device_count())
        
        for i in range(torch.cuda.device_count()):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
            print(f"GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
        
        # Test GPU computation
        print("\n--- Testing GPU computation ---")
        device = torch.device("cuda:0")
        
        # Create a tensor on GPU
        x = torch.randn(1000, 1000, device=device)
        y = torch.randn(1000, 1000, device=device)
        
        # Perform matrix multiplication on GPU
        start_time = torch.cuda.Event(enable_timing=True)
        end_time = torch.cuda.Event(enable_timing=True)
        
        start_time.record()
        result = torch.matmul(x, y)
        end_time.record()
        
        torch.cuda.synchronize()
        elapsed_time = start_time.elapsed_time(end_time)
        
        print(f"Matrix multiplication (1000x1000) completed in {elapsed_time:.2f} ms")
        print(f"Result shape: {result.shape}")
        print("GPU computation successful!")
        
    else:
        print("CUDA is not available. Running on CPU.")

if __name__ == "__main__":
    check_gpu_availability()