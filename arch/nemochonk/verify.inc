// Included in the AQL worker. read, write and reduce_write capture b by reference.
{
    Scratch* rows=rank.verify_rows;
    const bool replay=greedy && std::getenv("NEMO_GDP_REPLAY") && std::string(std::getenv("NEMO_GDP_REPLAY"))=="1";
    Scratch* original=b;
    auto each=[&](auto fn) {
        for(int t=0;t<m;++t) {
            b=rows+t;
            fn(t);
        }
        b=original;
    };
    auto project=[&](const std::string& name,const float* x,float* y,int n,int shards=1) {
        launch_verify<3072>(n/8,weight(name+".weight",size_t(n)*D*shards),x,y,m);
    };
    auto merge=[&](const std::string& port) {
        NEMO_LAUNCH(verify_write,dim3(peer_blocks,m),256,rows,rank.aql.inbox,ranks[1-i].aql.inbox,
            weight(port+".writer.discount.retention_logit",3),weight(port+".writer.write_logit",3));
    };
    auto& r=rows[0];
    auto read_rows=[&](const std::string& port,const std::string& norm,const std::string& shortcut="") {
        const U* second=shortcut.empty()?nullptr:weight(shortcut+"shortcut_moe_reader.read_logit",3);
        const U* gain=shortcut.empty()?nullptr:weight(shortcut+"shortcut_moe_pre_norm.weight",D);
        NEMO_LAUNCH(verify_read,dim3(second?2:1,m),256,rows,weight(port+".read_logit",3),weight(norm+".weight",D),second,gain);
    };
    NEMO_LAUNCH(verify_embed,dim3(12,m),256,rows,weight("tok_embeddings.weight",262144*D),original->verify_input);
    for(int l=begin;l<end;++l) {
        char type=hybrid_pattern[l];
        if(type=='E') continue;
        const auto p="layers."+std::to_string(l)+".", a=p+"attention.", idx=a+"indexer.";
        bool shortcut=rank.tables[l]!=nullptr;
        if(type!='-') {
            read_rows(p+"attention_connection.reader",p+"attention_norm",shortcut?p:"");
            if(type=='M') {
                launch_verify<3072>(9264/8,reinterpret_cast<const U*>(rank.tensors.at(a+"fused")),
                    r.x,r.packed_gdp,m);
                VerifyStates states{};
                states.base=static_cast<gdp_detail::State*>(rank.states[l]);
                for(int t=0;t<m;t++) states.next[t]=static_cast<gdp_detail::State*>(rank.snap[t][l]);
                // Every prompt row is accepted; the last convolution reads
                // the preceding snapshot, so its destination may be the anchor.
                if(!logits) states.next[m-1]=states.base;
                constexpr int heads=gdp_detail::H, steps=gdp_detail::N;
                NEMO_LAUNCH(verify_prepare,heads*(1+2*steps)+(heads*steps+31)/32,32,rows,m,states,
                    weight(a+"q_conv1d.weight",4*3072),weight(a+"k_conv1d.weight",4*9216),weight(a+"v_conv1d.weight",4*4608),
                    weight(a+"decay.A_log",24),weight(a+"decay.dt_bias",24));
                if(!logits && std::getenv("NEMO_PROMPT_GDP")) NEMO_LAUNCH(prompt_gdp,heads,gdp_detail::V*8,rows,m,states,weight(a+"o_norm.weight",1536));
                else if(replay) NEMO_LAUNCH(record_gdp,heads,gdp_detail::V*8,rows,m,states,weight(a+"o_norm.weight",1536));
                else NEMO_LAUNCH(verify_recur,heads,gdp_detail::V*8,rows,m,states,weight(a+"o_norm.weight",1536));
                launch_verify<768>(D/8,weight(a+"wo.weight",D*1536),r.mix,r.y,m);
            } else {
                verify_dsa_projections(rows,m,weight(a+"wq.weight",4096*D),weight(a+"wk.weight",256*D),
                    weight(a+"wv.weight",256*D),weight(idx+"wk.weight",128*D));
                if(pos+m>2048) {
                    each([&](int) {
                        NEMO_LAUNCH(normalize,1,256,b->x,static_cast<const U*>(nullptr),weight(idx+"q_input_norm.weight",D),
                            weight(idx+"q_input_norm.bias",D),b->y,D);
                        mv(idx+"weights_proj",b->x,b->iw,D,4);
                    });
                    project(idx+"wq_b",r.y,r.iq,512);
                }
                if(pos+m<=2048) verify_dense_dsa(rows,m,rank.states[l],capacity,pos,
                    weight(idx+"k_norm.weight",128),weight(idx+"k_norm.bias",128));
                else each([&](int t) {
                    run_dsa(rank.states[l],pos+t,capacity,b->q,b->k,b->v,b->iq,b->ik,b->iw,
                        weight(idx+"k_norm.weight",128),weight(idx+"k_norm.bias",128),b->mix,b->input+1);
                });
                launch_verify<2048>(D/8,weight(a+"wo.weight",D*4096),r.mix,r.y,m);
            }
            if(shortcut && overlap && m<=4 && std::getenv("NEMO_VERIFY_OVERLAP")) {
                launch_overlap(rows,m,rank.aql.inbox,ranks[1-i].aql.inbox,
                    weight(p+"attention_connection.writer.discount.retention_logit",3),
                    weight(p+"attention_connection.writer.write_logit",3),
                    weight(p+"gate.weight",512*D),weight(p+"routed_expert_down_proj.weight",768*D));
            } else merge(p+"attention_connection");
        }
        if(shortcut || type=='-') {
            read_rows(p+"ffn_connection.reader",p+"ffn_norm");
            int width=shortcut?4096:12288;
            auto f=p+(shortcut?"shared_experts.":"ffn.ffn.");
            launch_verify<3072,true>(width/(8*tp),weight(f+"w1.weight",D*width),r.x,r.hidden,m);
            if(shortcut) {
                if(overlap && m<=4 && std::getenv("NEMO_VERIFY_OVERLAP"))
                    launch_verify<2048>(D/8,weight(f+"w2.weight",D*width),r.hidden,r.arms,m);
                else launch_shared(rows,m,weight(f+"w2.weight",D*width),
                    weight(p+"gate.weight",512*D),weight(p+"routed_expert_down_proj.weight",768*D));
                auto& bias=w.at(p+"router_biases");
                if(bias.dtype!="F32" || bias.size()!=512) throw std::runtime_error("bad routing bias");
                NEMO_LAUNCH(verify_route,m,32,rows,reinterpret_cast<const float*>(rank.tensors.at(p+"router_biases")),rank.tables[l]);
                launch_moe_rows(r.selected,r.latent,r.hidden,r.arms+D,m,sizeof(Scratch));
                NEMO_LAUNCH(verify_latent,dim3(1,m),256,rows,rank.aql.inbox,ranks[1-i].aql.inbox,
                    weight(p+"routed_expert_norm.weight",768));
                launch_verify<768>(D/8,weight(p+"routed_expert_up_proj.weight",D*768),r.latent,r.y,m);
                NEMO_LAUNCH(verify_residual,dim3(12,m),256,rows,weight(p+"ffn_connection.writer.discount.retention_logit",3),
                    weight(p+"ffn_connection.writer.write_logit",3));
            } else {
                launch_verify<6144>(D/8,weight(f+"w2.weight",D*width),r.hidden,r.y,m);
                merge(p+"ffn_connection");
            }
        }
        check(hipGetLastError());
    }
    read_rows("wide_residual_readout","norm");
    if(!logits || lookup_cache) {
        const std::string a="mtp_layers.0.attention.", idx=a+"indexer.";
        NEMO_LAUNCH(prompt_inputs,dim3(2,m),256,rows,original,weight("tok_embeddings.weight",262144*D),
                    weight("mtp_norm_e.weight",D),weight("mtp_norm_h.weight",D));
        if(!logits) NEMO_LAUNCH(prompt_commit,D/256,256,original,rows,m);
        launch_verify<6144>(D/8,weight("mtp_linear.weight",2*D*D),r.draft,r.residual,m);
        NEMO_LAUNCH(prompt_norm,m,256,rows,weight("mtp_layers.0.attention_norm.weight",D));
        NEMO_LAUNCH(prompt_kv,dim3(640/8,m),256,rows,weight(a+"wk.weight",256*D),
                    weight(a+"wv.weight",256*D),weight(idx+"wk.weight",128*D));
        auto* keys=static_cast<float*>(rank.states[72]);
        auto* vals=keys+capacity*dsa_detail::dim;
        NEMO_LAUNCH(prompt_append,m,256,rows,keys,vals,vals+capacity*dsa_detail::dim,
                    weight(idx+"k_norm.weight",128),weight(idx+"k_norm.bias",128));
        if(!logits) co_return;
    }
    if(rank.int8_head) {
        each([&](int) {
            NEMO_LAUNCH(lm_int8,131072/8,256,rank.tensors.at("output.weight"),b->x,b->logits);
        });
    } else if(m<=4 && std::getenv("NEMO_HEAD_TILE")) {
        auto* head=weight("output.weight",size_t(262144)*D);
        if(m==2) NEMO_LAUNCH((verify_head<2,12>),131072/8,256,head,rows);
        else if(m==3) NEMO_LAUNCH((verify_head<3,8>),131072/8,256,head,rows);
        else NEMO_LAUNCH((verify_head<4,4>),131072/8,256,head,rows);
    } else project("output",r.x,r.logits,131072,tp);
    if(greedy) {
        NEMO_LAUNCH(verify_winners,dim3(128,m),256,rows,i);
        NEMO_LAUNCH(verify_global,dim3(1,m),256,rows,i,rank.aql.inbox,ranks[1-i].aql.inbox);
        VerifyStates anchors{rank.anchors[0],{}};
        for(int t=0;t<m;++t) anchors.next[t]=rank.anchors[t+1];
        if(replay) NEMO_LAUNCH(replay_gdp,dim3(gdp_detail::H*gdp_detail::V*gdp_detail::K/256,32),256,original,rows,m,anchors);
        else NEMO_LAUNCH(verify_commit,512,256,original,rows,m,anchors);
    }
    check(hipGetLastError());
}
