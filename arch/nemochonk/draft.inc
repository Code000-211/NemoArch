// MTP consumes the next token and the previous target readout. Neither the
// target's wide streams nor its DSA state are part of the draft residual.
{
    const std::string p="mtp_layers.0.", a=p+"attention.", idx=a+"indexer.";
    NEMO_LAUNCH(draft_inputs,2,256,weight("tok_embeddings.weight",262144*D),input,b->target,
        weight("mtp_norm_e.weight",D),weight("mtp_norm_h.weight",D),b->draft);
    mv("mtp_linear",b->draft,b->residual,2*D,D);
    NEMO_LAUNCH(draft_pre_norm,logits?2:1,256,b->residual,weight(p+"attention_norm.weight",D),
        weight(p+"shortcut_moe_pre_norm.weight",D),b->x,b->routed);

    if(!logits) {
        NEMO_LAUNCH(draft_kv,640/8,256,b,weight(a+"wk.weight",256*D),weight(a+"wv.weight",256*D),
            weight(idx+"wk.weight",128*D));
        auto* keys=static_cast<float*>(rank.states[72]);
        auto* vals=keys+capacity*dsa_detail::dim;
        NEMO_LAUNCH(dsa_detail::append,1,256,keys,vals,vals+capacity*dsa_detail::dim,b->k,b->v,b->ik,
            weight(idx+"k_norm.weight",128),weight(idx+"k_norm.bias",128),input+1);
        co_return;
    }
    NEMO_LAUNCH(dsa_projections,2688/8,256,b->x,weight(a+"wq.weight",4096*D),
        weight(a+"wk.weight",256*D),weight(a+"wv.weight",256*D),weight(idx+"wk.weight",128*D),
        b->q,b->k,b->v,b->ik);
    if(pos>=2048) {
        NEMO_LAUNCH(normalize,1,256,b->x,static_cast<const U*>(nullptr),
            weight(idx+"q_input_norm.weight",D),weight(idx+"q_input_norm.bias",D),b->y,D);
        mv(idx+"wq_b",b->y,b->iq,D,512);
        mv(idx+"weights_proj",b->x,b->iw,D,4);
    }
    run_dsa(rank.states[72],pos,capacity,b->q,b->k,b->v,b->iq,b->ik,b->iw,
        weight(idx+"k_norm.weight",128),weight(idx+"k_norm.bias",128),b->mix,input+1);
    mv(a+"wo",b->mix,b->y,4096,D,2);
    NEMO_LAUNCH(draft_attention,1,256,b->y,rank.aql.inbox,ranks[1-i].aql.inbox,
        b->residual,weight(p+"ffn_norm.weight",D),b->x);

    // Shared FFN uses post-attention x; routing uses the saved pre-attention shortcut.
    gemv.shared.launch<true>(weight(p+"shared_experts.w1.weight",D*4096),b->x,b->hidden,4096/tp);
    NEMO_LAUNCH(shared_gate_latent,(D+512+768)/8,256,weight(p+"shared_experts.w2.weight",D*4096),
        b->hidden,b->arms,weight(p+"gate.weight",512*D),weight(p+"routed_expert_down_proj.weight",768*D),
        b->routed,b->scores,b->latent);
    const auto& bias=w.at(p+"router_biases");
    if(bias.dtype!="F32" || bias.size()!=512) throw std::runtime_error("bad MTP routing bias");
    NEMO_LAUNCH(wave_route,1,32,b->scores,reinterpret_cast<const float*>(rank.tensors.at(p+"router_biases")),
        rank.tables[72],b->selected);
    launch_moe(b->selected,b->latent,b->hidden,b->arms+D);
    NEMO_LAUNCH(exchange_latent,1,256,b->arms,rank.aql.inbox,ranks[1-i].aql.inbox,
        weight(p+"routed_expert_norm.weight",768),b->latent);
    mv(p+"routed_expert_up_proj",b->latent,b->y,768,D);
    NEMO_LAUNCH(draft_output,1,256,b->residual,b->y,b->arms,weight("mtp_norm.weight",D),b->target);
}
