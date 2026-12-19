// ncx_peer_engine.inc - Engine::setup_experts_peer (included by ncx_main.cu after the Engine definition; nc-peer lane)
//
// Called from setup_experts() when --peer-device is given. Splits the routed experts over this card (device 0, trunk + KV +
// scratch already allocated) and the peer card with ncx::peer_plan_owner and uploads each share. Both shares are fully VRAM
// resident, there is no pool in this mode: the two cards must be able to hold every expert slab.
void Engine::setup_experts_peer() {
    const double t0 = now_s();
    std::string err;
    peer.reset(new ncx::PeerExperts());
    if (!peer->init(pack, 0, peer_dev, Tmax, peer_staged, err)) { std::fprintf(stderr, "[ncx] peer: %s\n", err.c_str()); std::exit(6); }
    CK(cudaSetDevice(0));
    size_t fb = 0, tb = 0;
    cudaMemGetInfo(&fb, &tb);
    const size_t used_now = tb - fb;
    size_t budget_total = tb;
    if (vram_cap_gib > 0) budget_total = std::min<size_t>(tb, (size_t)(vram_cap_gib * 1073741824.0));
    const size_t reserve0 = (size_t)(acfg.reserve_gib * 1073741824.0) + (size_t)(vision_gib_plan * 1073741824.0) + (96ull << 20);
    uint64_t cap[2];
    cap[0] = budget_total > used_now + reserve0 ? budget_total - used_now - reserve0 : 0;
    {
        size_t f1 = peer->peer_free_bytes();
        size_t t1 = 0;
        CK(cudaSetDevice(peer_dev));
        size_t fx = 0;
        cudaMemGetInfo(&fx, &t1);
        CK(cudaSetDevice(0));
        size_t b1 = t1;
        if (vram_cap1_gib > 0) b1 = std::min<size_t>(t1, (size_t)(vram_cap1_gib * 1073741824.0));
        const size_t used1 = t1 - f1;
        const size_t reserve1 = (size_t)(0.375 * 1073741824.0) + (96ull << 20);
        cap[1] = b1 > used1 + reserve1 ? b1 - used1 - reserve1 : 0;
    }
    double share0 = peer_share0 > 0 ? peer_share0 : 0.25;
    ncx::PeerPlan pp;
    if (!ncx::peer_plan_owner(pack, cap, share0, pp, err)) {
        std::fprintf(stderr, "[ncx] peer: %s (experts %.2f GiB, room %.2f GiB on GPU0 + %.2f GiB on GPU%d)\n", err.c_str(), pack.sec_len[4] / 1073741824.0,
                     cap[0] / 1073741824.0, cap[1] / 1073741824.0, peer_dev);
        std::exit(6);
    }
    ncx::ExpDesc* d_tab0 = nullptr;
    if (!peer->load_shards(pack, pp, d_tab0, err)) { std::fprintf(stderr, "[ncx] peer: %s\n", err.c_str()); std::exit(8); }
    CK(cudaSetDevice(0));
    bytes_experts = (size_t)peer->shard_bytes(0);
    tier.full = true;  // fully resident: bench stats report hit rate 1.0 and no SSD reads
    tier.slot_bytes = 0;
    std::fprintf(stderr,
                 "[ncx] experts: PEER EP-2 (%s), GPU0 %.2f GiB (%.1f%% of bytes, heat share %.3f, target %.2f) + GPU%d %.2f GiB; room was %.2f / %.2f GiB; load %.1fs\n",
                 peer->p2p() ? "P2P direct" : "host-staged", peer->shard_bytes(0) / 1073741824.0, 100.0 * (double)pp.bytes[0] / (double)(pp.bytes[0] + pp.bytes[1]),
                 pp.share0, share0, peer_dev, peer->shard_bytes(1) / 1073741824.0, cap[0] / 1073741824.0, cap[1] / 1073741824.0, now_s() - t0);
}
