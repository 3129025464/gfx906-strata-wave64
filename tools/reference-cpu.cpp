// Pinned llama.cpp b13664, CPU-only independent inference and optional
// top-10 expert traces on separate calibration prompts. No HTTP listener.
#include "llama.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace {
using namespace std;
using Clock = chrono::steady_clock;
constexpr int NL=48, K=10, NE=512;
void require(bool ok, const char *why) {
    if (!ok) { cerr << "FAIL: " << why << endl; exit(2); }
}
string read_text(const string &name) {
    ifstream f(name); require(bool(f), "cannot read input");
    return string(istreambuf_iterator<char>(f), {});
}
struct Trace {
    int n = 0, count = 0;
    array<bool, NL> seen{};
    vector<int32_t> ids;
    void start(int tokens) {
        n=tokens; count=0; seen.fill(false);
        ids.assign(n*NL*K,-1);
    }
};
bool record(ggml_tensor *t, bool ask, void *ptr) {
    int l=-1; char suffix=0;
    if (sscanf(t->name,"ffn_moe_weights-%d%c",&l,&suffix)!=1 || t->op!=GGML_OP_GET_ROWS) return !ask;
    auto &tr=*static_cast<Trace*>(ptr);
    if (tr.n!=1) return !ask;  // Last prompt row may be cropped. Decode only.
    if (ask) return true;
    auto *sel=t->src[1];
    if (tr.count==0 && l!=0) cerr<<"layer0="<<l<<endl;
    if (!sel || sel->ne[0]!=K || sel->ne[1]!=1 || l<0 || l>=NL || tr.seen[l])
        cerr<<"trace mismatch "<<t->name<<" "<<l<<" "<<(sel?sel->ne[0]:0)<<" "<<(sel?sel->ne[1]:0)<<endl;
    require(l>=0 && l<NL && !tr.seen[l] && sel && sel->type==GGML_TYPE_I32 &&
        sel->ne[0]==K && sel->ne[1]==tr.n && sel->nb[0]==sizeof(int32_t) &&
        sel->data && sel->buffer && ggml_backend_buffer_is_host(sel->buffer), "unexpected CPU routing tensor");
    tr.seen[l]=true; ++tr.count;
    for (int j=0;j<tr.n;++j) {
        auto *row=tr.ids.data()+(j*NL+l)*K;
        memcpy(row,static_cast<const char*>(sel->data)+sel->nb[1]*j,K*sizeof(int32_t));
        for(int i=0;i<K;++i) require(row[i]>=0 && row[i]<NE && find(row,row+i,row[i])==row+i,"invalid top-k");
    }
    return true;
}
vector<llama_token> tokens(const llama_vocab *v, const string &name) {
    string text=read_text(name+".txt");
    vector<llama_token> ids(2048);
    int n=llama_tokenize(v,text.data(),int(text.size()),ids.data(),int(ids.size()),false,true);
    require(n>0 && n<=256,"invalid prompt length");
    ids.resize(n);
    ifstream ref(name+".ids");
    vector<llama_token> want(istream_iterator<llama_token>(ref), {});
    require(ids==want,"token ID mismatch");
    return ids;
}
llama_context *context(llama_model *m, Trace *tr, bool diagnostic = false) {
    auto p=llama_context_default_params();
    p.n_ctx=diagnostic ? 4608 : 1536; p.n_batch=p.n_ubatch=256; p.n_seq_max=1;
    p.n_threads=p.n_threads_batch=16; p.offload_kqv=false; p.op_offload=false;
    p.type_k=p.type_v=GGML_TYPE_F16;
    if(tr) { p.cb_eval=record; p.cb_eval_user_data=tr; }
    auto *ctx=llama_init_from_model(m,p);
    require(ctx,"context creation"); return ctx;
}
void run(llama_context *ctx, const llama_vocab *v, const string &name, int cap, Trace *tr) {
    auto ids=tokens(v,name);
    cout<<"input "<<name<<" ids="<<ids.size()<<" match"<<endl;
    ofstream out;
    if (tr) out.open(name+".routes",ios::binary);
    else out.open(name + (cap == 1024 ? ".1024.ids" : ".4096.ids"));
    require(bool(out),"cannot create output");
    auto *batch=llama_batch_ext_init(ctx); require(batch,"batch allocation");
    int pos=0, generated=0;
    bool eos=false;
    const auto start=Clock::now();
    for (int step=0;step<cap;step++) {
        llama_batch_ext_clear(batch);
        for(int j=0;j<int(ids.size());++j) {
            int k=llama_batch_ext_add_token(batch,0,ids[j]);
            llama_pos p=pos++;
            require(k==j && llama_batch_ext_set_pos(batch,k,&p) &&
                llama_batch_ext_set_output_logits(batch,k,j+1==int(ids.size())), "batch setup");
        }
        if (tr) tr->start(int(ids.size()));
        require(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"decode");
        auto *logits=llama_get_logits_ith(ctx,-1);
        require(logits,"missing logits");
        if(tr && ids.size()==1) {
            require(tr->count==NL,"incomplete layer trace");
            out.write(reinterpret_cast<const char*>(tr->ids.data()),tr->ids.size()*sizeof(int32_t));
        }
        const int n=llama_vocab_n_tokens(v);
        int best=-1;
        for(int j=0;j<n;++j) {
            require(!isnan(logits[j]) && logits[j]!=INFINITY,"bad logit");
            if(best<0 || logits[j]>logits[best]) best=j;
        }
        require(best>=0 && isfinite(logits[best]),"no finite logits");
        if(llama_vocab_is_eog(v,best)) { eos=true; break; }
        if(!tr) out<<best<<'\n';
        ids.assign(1,best); ++generated;
        if(!tr && (generated==1 || generated%100==0))
            cout<<"generated="<<generated<<" elapsed="<<chrono::duration<double>(Clock::now()-start).count()<<endl;
    }
    out.close();require(bool(out),"write failed");
    llama_batch_ext_free(batch);
    cout<<"done "<<name<<" generated="<<generated<<" eog="<<eos<<" processed="<<pos<<endl;
}
}
int main(int argc,char **argv) {
    require(argc>=3,"usage: reference gguf --check|--qa|--diagnose|--collect [calibration stems...]");
    string mode=argv[2];
    require(mode=="--check" || mode=="--qa" || mode=="--diagnose" || mode=="--collect","invalid mode");
    if (mode=="--check" || mode=="--collect") require(argc>3,"missing input stems");
    for(int i=3;i<argc;++i) {
        const string stem=argv[i];
        if(mode=="--check" && stem=="qa") continue;
        require(stem.rfind("data",0)==0 && stem.size()>4 && stem.size()<=6 &&
                stem.find_first_not_of("0123456789",4)==string::npos, "invalid calibration stem");
    }
    ggml_backend_load_all(); llama_backend_init();
    auto p=llama_model_default_params();
    p.n_gpu_layers=0; p.load_mode=LLAMA_LOAD_MODE_MMAP; p.use_extra_bufts=false; p.load_mtp=false;
    p.vocab_only=mode=="--check";
    auto *m=llama_model_load_from_file(argv[1],p); require(m,"model load");
    auto *v=llama_model_get_vocab(m);
    require(v && llama_vocab_n_tokens(v)==248320,"vocab");
    if(mode=="--check") {
        for(int i=3;i<argc;++i) tokens(v,argv[i]);
        cout<<"checked "<<(argc-3)<<" prompts"<<endl;
    } else {
        if(mode=="--qa" || mode=="--diagnose") {
            const bool diagnostic=mode=="--diagnose";
            auto *ctx=context(m,nullptr,diagnostic);
            run(ctx,v,"qa",diagnostic ? 4096 : 1024,nullptr);
            llama_free(ctx);
        }
        if(argc>3) {
            Trace tr;
            auto *ctx=context(m,&tr);
            for(int i=3;i<argc;++i) {
                llama_memory_clear(llama_get_memory(ctx),true);
                run(ctx,v,argv[i],33,&tr);
            }
            llama_free(ctx);
        }
    }
    llama_model_free(m); llama_backend_free();
}
