// Generic bytecode-contract.md runner that loads real named input data from
// a file, instead of run_program's synthetic (i - N/2) generator.
//
// Reads each input's name straight from the bytecode's own header -- the
// same generic bytecode.inputs() loop run_program.cpp already uses -- and
// looks it up in a data file, in main_llama.cpp's own <name> <count> /
// values format (loadData() below is that function, unchanged). Binding
// by name against whatever the bytecode itself declares means this is not
// tied to one particular model's shape or slot order, unlike
// main_llama.cpp's hand-written slotNames() list.
//
// Build (from runtime/bytecode-vm/):
//   cmake -S . -B build
//   cmake --build build --target run_with_data
//
// Run:
//   ./build/run_with_data <bytecode-file> <data-file>

#include <iostream>
#include <fstream>
#include <map>
#include <string>
#include <vector>
#include "bytecode.h"
#include "vm_core.h"
#include "hal/emunpu_device.h"
#include "error.h"

namespace {

// Reads the data file. One array per block:
//   <name> <count>
//   <value> <value> ...
Error loadData(const std::string& path,
               std::map<std::string, std::vector<float> >& out) {
    std::ifstream file(path.c_str());
    if (!file) {
        return makeError("cannot open data file: " + path, 0);
    }

    std::string name;
    int count = 0;
    while (file >> name >> count) {
        if (count < 0) {
            return makeError("negative count for array " + name, 0);
        }
        std::vector<float> values(count);
        for (int i = 0; i < count; ++i) {
            if (!(file >> values[i])) {
                return makeError("data file ended inside array " + name, 0);
            }
        }
        out[name] = values;
    }
    return ok();
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: " << argv[0] << " <bytecode-file> <data-file>" << std::endl;
        return 2;
    }

    Bytecode bytecode;
    Error err = bytecode.loadFromFile(argv[1]);
    if (!err.ok) { report(err); return 1; }

    std::map<std::string, std::vector<float> > data;
    err = loadData(argv[2], data);
    if (!err.ok) { report(err); return 1; }

    emunpuDevice npu;
    err = npu.status();
    if (!err.ok) { report(err); return 1; }

    VM vm(&npu);
    err = vm.bindSignature(bytecode);
    if (!err.ok) { report(err); return 1; }

    for (std::map<int, SlotDecl>::const_iterator it = bytecode.inputs().begin();
         it != bytecode.inputs().end(); ++it) {
        int slot = it->first;
        const SlotDecl& decl = it->second;

        std::map<std::string, std::vector<float> >::iterator found = data.find(decl.name);
        if (found == data.end()) {
            std::cerr << "no data provided for input '" << decl.name
                      << "' (slot " << slot << ")" << std::endl;
            return 1;
        }

        std::vector<float>& values = found->second;
        int expectedCount = decl.bytes / 4;
        if (decl.bytes % 4 != 0 || static_cast<int>(values.size()) != expectedCount) {
            std::cerr << "input '" << decl.name << "' needs " << expectedCount
                      << " floats (" << decl.bytes << " bytes), data file gave "
                      << values.size() << " floats" << std::endl;
            return 1;
        }

        err = vm.setInput(slot, values.data(), decl.bytes);
        if (!err.ok) { report(err); return 1; }

        std::cout << "input  slot " << slot << " (" << decl.name << "):";
        for (size_t i = 0; i < values.size(); ++i)
            std::cout << " " << values[i];
        std::cout << std::endl;
    }

    err = vm.execute(bytecode.get_instructions());
    if (!err.ok) { report(err); return 1; }

    for (std::map<int, SlotDecl>::const_iterator it = bytecode.outputs().begin();
         it != bytecode.outputs().end(); ++it) {
        int slot = it->first;
        const SlotDecl& decl = it->second;
        std::vector<float> out(decl.bytes / 4);
        err = vm.getOutput(slot, out.data(), decl.bytes);
        if (!err.ok) { report(err); return 1; }

        std::cout << "output slot " << slot << " (" << decl.name << "):";
        for (size_t i = 0; i < out.size(); ++i)
            std::cout << " " << out[i];
        std::cout << std::endl;
    }

    return 0;
}
