#include "cuda_device.h"

#include "../error.h"
#include <string>
#include <iostream>
#include <cuda_runtime.h>
#include "kernels.h"


cudaDevice::cudaDevice() { registerKernels(); }

Error cudaDevice::allocate(int size,int line_number,DeviceHandle& out_handle){

    void* dev_ptr;
    cudaError_t err = cudaMalloc(&dev_ptr, size);
    if (err != cudaSuccess) {
      
        return makeError("device allocation failed "+std::string(cudaGetErrorString(err)), false, line_number);
    }
    int id = (int)buffer_table.size();
    buffer_table.push_back({size, false, dev_ptr}); //keeing track of the device allocate data
    std::cout<<"[cuda] alloc buffer "<<id<<" ("<<size<<" bytes)"<<std::endl;

    out_handle = id;
    return ok();
}

Error cudaDevice::isValidHandle(DeviceHandle h, int line) {
    if (h < 0 || h >= (int)buffer_table.size()) {
        return makeError("invalid buffer id", line);
    }
    if (buffer_table[h].freed) {
        return makeError("buffer already freed", line);
    }
    return ok();
}



Error cudaDevice:: free(DeviceHandle  buffer_id,int line_number){

     RETURN_IF_ERROR(isValidHandle(buffer_id, line_number));
        cudaError_t err = cudaFree(buffer_table[buffer_id].dev_ptr);
        if(err != cudaSuccess){

            return makeError("cudaFree failed with error: "+std::string(cudaGetErrorString(err)), line_number);
        }
        buffer_table[buffer_id].freed = true;
        buffer_table[buffer_id].dev_ptr = nullptr;
        std::cout<<"[cuda] free buffer "<<buffer_id<<std::endl;
          

        
    return ok();
    }


Error cudaDevice:: upload(DeviceHandle buffer_id, const void* src, int size, int line_number){

             RETURN_IF_ERROR(isValidHandle(buffer_id, line_number));

       
             cudaError_t err = cudaMemcpy(devicePtr(buffer_id), src, size, cudaMemcpyHostToDevice);
             if(err != cudaSuccess){
                 return makeError("cudaMemcpy (H2D) failed with error: "+std::string(cudaGetErrorString(err)), line_number);
                
             }
             std::cout<<"[cuda] upload "<<size<<" bytes -> buffer "<<buffer_id<<std::endl;
             return ok();
         }


Error cudaDevice:: download(DeviceHandle buffer_id, void* dst, int size, int line_number){

                 RETURN_IF_ERROR(isValidHandle(buffer_id, line_number));

                 cudaError_t err = cudaMemcpy(dst, devicePtr(buffer_id), size, cudaMemcpyDeviceToHost);
                 if(err != cudaSuccess){
                     return makeError("cudaMemcpy (D2H) failed with error: "+std::string(cudaGetErrorString(err)), line_number);
                 }
                 std::cout<<"[cuda] download "<<size<<" bytes <- buffer "<<buffer_id<<std::endl;
                 return ok();
             }


             
    std::string cudaDevice::name() const {
        return "cuda";
    }

    DeviceLimits cudaDevice::limits() const {

        //values here are temporary, we can query the device for actual values if needed
        //we will handle it when we implement the actual cuda device
        DeviceLimits limits;
        limits.max_allocation_bytes = 1073741824; // 1 GB
        limits.total_memory_bytes = 1073741824;   // 1 GB
        limits.alignment_bytes = 4;               // 4 bytes for FP32
        limits.max_live_buffers = 0;              // no limit on live buffers
        return limits;
    }


    Error cudaDevice::registerKernels(){
        // kernel 0: vec_mm_Kernel - 3 buffers (x, y, z), 3 scalars (n, width, height)
        kernel_table[0] = [this](const KernelContext& ctx){
            return launchGenericKernel("vec_mm_Kernel", (void*)vec_mm_Kernel, 3, 3, ctx);
        };
        // kernel 1: vec_add_Kernel - 3 buffers (x, y, z), 1 scalar (n)
        kernel_table[1] = [this](const KernelContext& ctx){
            return launchGenericKernel("vec_add_Kernel", (void*)vec_add_Kernel, 3, 1, ctx);
        };
        // kernel 2: relu_Kernel - 2 buffers (x, z), 1 scalar (n)
        kernel_table[2] = [this](const KernelContext& ctx){
            return launchGenericKernel("relu_Kernel", (void*)relu_Kernel, 2, 1, ctx);
        };
        // kernel 3: bias_add_Kernel - 3 buffers (x, bias, z), 2 scalars (n, out_features)
        kernel_table[3] = [this](const KernelContext& ctx){
            return launchGenericKernel("bias_add_Kernel", (void*)bias_add_Kernel, 3, 2, ctx);
        };
        return ok();
    }

Error  cudaDevice:: launchGenericKernel(const char* name,
                   void* kernel_fn,
                   int expected_buffers,
                   int expected_scalars,
                   const KernelContext& ctx){

    if(ctx.num_buffers != expected_buffers){

        return makeError("wrong number of buffers for kernel", ctx.line_number);
    }
    if(ctx.num_scalars != expected_scalars){
        return makeError(std::string(name)+" expects exactly "+std::to_string(expected_scalars)+" scalars", ctx.line_number);
    }

    const auto& args = *ctx.args;

    std::vector<float*> buffer_ptrs(expected_buffers);
    for(int i = 0; i < expected_buffers; i++){
        buffer_ptrs[i] = (float*)devicePtr(args[ctx.buffers_start + i]);
    }

    std::vector<int> scalars(expected_scalars);
    for(int i = 0; i < expected_scalars; i++){
        scalars[i] = args[ctx.scalars_start + i];
    }

    // cudaLaunchKernel wants an array of pointers-TO-each-argument,
    std::vector<void*> kernel_args;
    for(auto& p : buffer_ptrs) kernel_args.push_back(&p);
    for(auto& s : scalars) kernel_args.push_back(&s);

    cudaError_t err = cudaLaunchKernel(kernel_fn, ctx.grid, ctx.block, kernel_args.data(), 0, 0);
    if(err != cudaSuccess){
        return makeError(std::string(name)+" launch failed: "+std::string(cudaGetErrorString(err)), ctx.line_number);
    }

    cudaError_t sync_err = cudaDeviceSynchronize();  // wait for the kernel to execute
    if(sync_err != cudaSuccess){
        return makeError(std::string(name)+" execution failed: "+std::string(cudaGetErrorString(sync_err)), ctx.line_number);
    }

    std::cout<<name<<" completed"<<std::endl;
    return ok();
    }

      Error cudaDevice::dispatch(const std::vector<int>& args, int line_number) {

          if(args.size() < 2) {
            
              return makeError("LAUNCH expected at least kernel_id and num_buffers", line_number);
          }
      
          int kernel_id = args[0];
          int num_buffers = args[1];
      
          if(num_buffers < 0) { 
            return makeError("LAUNCH has negative num_buffers", line_number);
          }
      
          size_t dims_start = 2 + (size_t)num_buffers;
          size_t num_scalars_index = dims_start + 6;
          if(args.size() <= num_scalars_index) { 
            return makeError("LAUNCH missing dimensions or num_scalars", line_number); }
      
          int num_scalars = args[num_scalars_index];
          if(num_scalars < 0) { return makeError("LAUNCH has negative num_scalars", line_number); }
      
          size_t expected_total = num_scalars_index + 1 + (size_t)num_scalars;
          if(args.size() != expected_total) { return makeError("LAUNCH arg count mismatch", line_number); }
      
          for(size_t i = 2; i < dims_start; ++i){
              RETURN_IF_ERROR(isValidHandle(args[i], line_number));
          }

          std::cout<<"Launching kernel ID "<<kernel_id<<" with "<<num_buffers<<" buffers, grid("
                    <<args[dims_start]<<","<<args[dims_start+1]<<","<<args[dims_start+2]<<"), block("
                    <<args[dims_start+3]<<","<<args[dims_start+4]<<","<<args[dims_start+5]<<"), "
                    <<num_scalars<<" scalar args"<<std::endl;
      
          auto it = kernel_table.find(kernel_id);
          if(it == kernel_table.end()){
              return makeError("unknown kernel_id ",line_number);
          }
      
          KernelContext ctx; //prepare the context for kernel to execute
          ctx.args = &args;
          ctx.buffers_start = 2;
          ctx.num_buffers = num_buffers;
          ctx.grid = dim3(args[dims_start], args[dims_start+1], args[dims_start+2]);
          ctx.block = dim3(args[dims_start+3], args[dims_start+4], args[dims_start+5]);
          ctx.scalars_start = num_scalars_index + 1;
          ctx.num_scalars = num_scalars;
       //   ctx.buffers = &buffers;
          ctx.line_number = line_number;
      
        return  it->second(ctx);  // looks up the registered lambda and calls it with ctx


      }

 Error cudaDevice::createView(DeviceHandle base, int64_t offset, int64_t length, int line, DeviceHandle& out_handle) {
       // For CUDA, we can just return the same handle since views are not supported in this implementation.

       return makeError("createView not supported in cudaDevice yet", line);
 }

 virtual Error cudaDevice::moveView(DeviceHandle view, int64_t offset, int line) {

return makeError("moveView not supported in cudaDevice yet", line);

 }
      
      //it will be called in the COPY with the buffer id and it will return the device pointer we set in  alloc ,
      void* cudaDevice::devicePtr(int id){
          return buffer_table[id].dev_ptr;
      }