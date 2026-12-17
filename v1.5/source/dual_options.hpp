#pragma once
#include <cstdlib>
#include <stdexcept>
#include <string>
namespace ace_unav::sensor {
struct DualOptions {
    static bool flag(const char* key) {
        auto v=std::getenv(key);
        if(!v || std::string(v)=="0") return false;
        if(std::string(v)=="1") return true;
        throw std::invalid_argument(std::string(key)+" requires 0/1");
    }
    bool reuse=flag("SGBM_PAIR_COST_REUSE");
    bool control=flag("SGBM_PAIR_CONTROL");
    bool v2=flag("SGBM_UD_WTA_V2");
    bool paired() const {return reuse || control;}
    bool sliding=flag("SGBM_PAIR_PATCH_V2");
    bool parallel_post=flag("SGBM_PAIR_PARALLEL_POST");
    DualOptions(){
        if((sliding || parallel_post) && !reuse)
            throw std::invalid_argument("A2/A3 requires SGBM_PAIR_COST_REUSE=1");
        if(reuse && control) throw std::invalid_argument("pair control excludes reuse");}
};
}
