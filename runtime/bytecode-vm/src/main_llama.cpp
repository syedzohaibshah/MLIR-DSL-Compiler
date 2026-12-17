// Host program for the generated Llama bytecode.
//
// Runs one full forward pass of a down-sized Llama-3: 3 token ids in,
// 3 rows of logits out. 2 layers, 2 heads, a causal mask.
//
// Build (from runtime/bytecode-vm/):
//   cmake -S . -B build
//   cmake --build build --target llama_test
//
// Run:
//   ./build/llama_test ../down-sized-llama3-explained/llama_step5.txt
//


#include <iostream>
#include <fstream>
#include <sstream>
#include <map>
#include <string>
#include <vector>
#include <cmath>
#include "bytecode.h"
#include "vm_core.h"
#include "hal/emunpu_device.h"
#include "error.h"
#include "io_handle.h"
#include "runtime_limits.h"

namespace {

const int N_LAYERS = 2;
const int N_HEADS  = 2;

// Reads the data file . One array per block:
//   <name> <count>
//   <value> <value> ...
Error loadData(const std::string& path,
               std::map<std::string, std::vector<float> >& out){

    std::ifstream file(path.c_str());
    if(!file){
        return makeError("cannot open data file: " + path, 0);
    }

    std::string name;
    int count = 0;
    while(file >> name >> count){
        if(count < 0){
            return makeError("negative count for array " + name, 0);
        }
        std::vector<float> values(count);
        for(int i = 0; i < count; ++i){
            if(!(file >> values[i])){
                return makeError("data file ended inside array " + name, 0);
            }
        }
        out[name] = values;
    }

    return ok();
}

// The input slot defined in header of bytecode file.
//

std::vector<std::string> slotNames(){

    std::vector<std::string> names;
    names.push_back("tokens");
    names.push_back("embedding");
    names.push_back("inv");
    names.push_back("mask");

    for(int layer = 0; layer < N_LAYERS; ++layer){
        std::ostringstream prefix;
        prefix << "L" << layer << "_";
        const std::string p = prefix.str();

        for(int h = 0; h < N_HEADS; ++h){
            std::ostringstream head;
            head << h;
            names.push_back(p + "wq" + head.str());
            names.push_back(p + "wk" + head.str());
            names.push_back(p + "wv" + head.str());
            names.push_back(p + "wo" + head.str());
        }
        names.push_back(p + "attn_norm");
        names.push_back(p + "ffn_norm");
        names.push_back(p + "w1");
        names.push_back(p + "w3");
        names.push_back(p + "w2");
    }
    names.push_back("final_norm");
    names.push_back("output_proj");

    return names;
}

}  // namespace

Error run(const std::string& bytecode_path, const std::string& data_path){

    std::map<std::string, std::vector<float> > data;
    RETURN_IF_ERROR(loadData(data_path, data));   //load input embeddings,weights from data file

    const std::vector<std::string> slots = slotNames(); //specify the input we have do define

    for(size_t i = 0; i < slots.size(); ++i){
        if(data.find(slots[i]) == data.end()){
            return makeError("data file has no array named " + slots[i], 0);
        }
    }
    if(data.find("expected") == data.end()simp){
        return makeError("data file has no array named expected", 0);
    }

    Bytecode bytecode;
    RETURN_IF_ERROR(bytecode.loadFromFile(bytecode_path)); //load the bytecode file 

    emunpuDevice npu;
    RETURN_IF_ERROR(npu.status()); //check if the device was created successfully

    RuntimeLimits limits;
    VM vm(&npu, limits);
    RETURN_IF_ERROR(vm.bindSignature(bytecode)); 

    // Slot number == position in the list.
    for(size_t i = 0; i < slots.size(); ++i){
        std::vector<float>& v = data[slots[i]];
        RETURN_IF_ERROR(vm.setInput(int(i), v.data(),
                                    int(v.size() * sizeof(float))));
    }

    RETURN_IF_ERROR(vm.execute(bytecode.get_instructions()));

    std::vector<float>& expected = data["expected"];
    std::vector<float> result(expected.size(), 0.0f);
    RETURN_IF_ERROR(vm.getOutput(0, result.data(),
                                 int(result.size() * sizeof(float))));

    // Tile order differs between host and device, so the result is close, not
    // bit-identical. 1e-4 relative is the unit tests' tolerance.
    /*scale adjusts the acceptable error according to the expected value's magnitude,
     preventing large values from being judged using an unnecessarily strict fixed error threshold.*/
    
    const float tolerance = 1e-4f;
    int bad = 0;
    for(size_t i = 0; i < result.size(); ++i){
        float scale = std::fmax(1.0f, std::fabs(expected[i]));
        if(std::fabs(result[i] - expected[i]) > tolerance * scale) ++bad;   //This is effectively a combined absolute-relative tolerance check:
    }

    // Print one row of logits per token.
    const size_t vocab = expected.size() / 3; // 16*3 = 48 -> 3 rows of 16 logits each. -> 48*4->192 bytes
    for(size_t row = 0; row < 3; ++row){
        std::cout << "row " << row << "  device: ";
        for(size_t i = 0; i < vocab; ++i){
            std::cout << result[row * vocab + i] << " ";
        }
        std::cout << "\n        expect: ";
        for(size_t i = 0; i < vocab; ++i){
            std::cout << expected[row * vocab + i] << " ";
        }
        std::cout << std::endl;
    }

    if(bad > 0){
        std::cout << "FAIL: " << bad << " of " << result.size()
                  << " values differ by more than " << tolerance << std::endl;
        return makeError("device result does not match the reference", 0);
    }

    std::cout << "PASS: all " << result.size() << " values match." << std::endl;
    return ok();
}

int main(int argc, char** argv){

    if(argc < 2){
        std::cerr << "usage: " << argv[0] << " <path to llama_step5.txt>"
                  << std::endl;
        return 1;
    }

    const std::string file = argv[1];
    const std::string dir = file.substr(0, file.find_last_of('/') + 1);

    Error err = run(file, dir + "llama_step5_data.txt");
    if(!err.ok){
        report(err);
        return 1;
    }
    return 0;
}
