//! Inkling 2 Small mixed k=1 / k=2 Trellis (TQ) routed experts launcher (inkling2/tq.cu).
const std = @import("std");
const cuda = @import("cuda");

pub const max_groups = 8;
pub const prompt_tile = 8;

pub const Group = extern struct {
    w_gate: u64 = 0,
    w_up: u64 = 0,
    w_down: u64 = 0,
    gain_gate: u64 = 0,
    gain_up: u64 = 0,
    gain_down: u64 = 0,
    sign_ff: u64 = 0,
    col_gu: u64 = 0,
    col_dn: u64 = 0,
    nb_gu: u64 = 0,
    nb_dn: u64 = 0,
    ida: i32 = 0,
    n_exp: i32 = 0,
    d_ff: i32 = 0,
    kb: i32 = 2,
    kb_dn: i32 = 2,
    _pad: i32 = 0,
};

pub const LayerArgs = extern struct {
    g: [max_groups]Group = @splat(.{}),
    sign_in: u64 = 0,
    n_groups: i32 = 0,
    H: i32 = 0,
    max_d_ff: i32 = 0,
    gate_cap: f32 = 4.0,
    up_cap: f32 = 25.0,
    has_col: i32 = 0,
};

pub const Scratch = struct {
    xq: u64 = 0, // int32 [prompt_rows, H]
    xsc: u64 = 0, // fp32 [prompt_rows, H/16]
    xzs: u64 = 0, // int32 [prompt_rows, H/16]
    aq: u64 = 0, // int32 [pairs, max_d_ff]
    asc: u64 = 0, // fp32 [pairs, max_d_ff/16]
    azs: u64 = 0, // int32 [pairs, max_d_ff/16]
};

pub const Kernels = struct {
    mod: ?cuda.Module = null,
    rot_bf16: cuda.Function = undefined,
    rot_bf16_col: cuda.Function = undefined,
    rot_act: cuda.Function = undefined,
    gu_ks1: cuda.Function = undefined,
    gu_ks2: cuda.Function = undefined,
    down_ks1: cuda.Function = undefined,
    down_ks2: cuda.Function = undefined,
    gu_prompt: cuda.Function = undefined,
    down_prompt: cuda.Function = undefined,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (cuda.kernels.inkling2_tq.len == 0) return .{};
        var mod = try cuda.Module.load(d, cuda.kernels.inkling2_tq);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .rot_bf16 = try mod.function("tf_ink2_tq_rot_bf16_q8"),
            .rot_bf16_col = try mod.function("tf_ink2_tq_rot_bf16_col_q8"),
            .rot_act = try mod.function("tf_ink2_tq_rot_act_q8"),
            .gu_ks1 = try mod.function("tf_ink2_tq_gu_decode_ks1"),
            .gu_ks2 = try mod.function("tf_ink2_tq_gu_decode_ks2"),
            .down_ks1 = try mod.function("tf_ink2_tq_down_decode_ks1"),
            .down_ks2 = try mod.function("tf_ink2_tq_down_decode_ks2"),
            .gu_prompt = try mod.function("tf_ink2_tq_gu_prompt"),
            .down_prompt = try mod.function("tf_ink2_tq_down_prompt"),
        };
    }

    pub fn unload(k: *Kernels) void {
        if (k.mod) |*m| m.unload();
        k.mod = null;
    }

    pub fn runDecode(
        k: *const Kernels,
        s: cuda.Stream,
        layer: LayerArgs,
        xm: u64,
        pick: u64,
        act: u64,
        y: u64,
        sc: Scratch,
        rows: usize,
        topk: usize,
    ) !void {
        const pairs = rows * topk;
        const h: usize = @intCast(layer.H);
        const max_d: usize = @intCast(layer.max_d_ff);

        // 1. Rotate BF16 input -> Q8
        if (layer.has_col != 0) {
            var a: cuda.Args = .{};
            a.add(xm);
            a.add(pick);
            a.add(layer);
            a.add(sc.xq);
            a.add(sc.xsc);
            a.add(sc.xzs);
            a.add(@as(i32, @intCast(topk)));
            try cuda.launch.launch(k.rot_bf16_col, .{ .grid = .{ .x = @intCast(h / 64), .y = @intCast(pairs) }, .block = .{ .x = 32 } }, s, &a);
        } else {
            var a: cuda.Args = .{};
            a.add(xm);
            a.add(layer.sign_in);
            a.add(sc.xq);
            a.add(sc.xsc);
            a.add(sc.xzs);
            a.add(layer.H);
            try cuda.launch.launch(k.rot_bf16, .{ .grid = .{ .x = @intCast(h / 64), .y = @intCast(rows) }, .block = .{ .x = 32 } }, s, &a);
        }
        // 2. Gate + Up + Soft-Capped SwiGLU -> act [pairs, max_d_ff]
        const ks2 = pairs <= 16;
        {
            var a: cuda.Args = .{};
            a.add(layer);
            a.add(pick);
            a.add(sc.xq);
            a.add(sc.xsc);
            a.add(sc.xzs);
            a.add(act);
            a.add(@as(i32, @intCast(topk)));
            const gx: u32 = @intCast(if (ks2) max_d / 32 else max_d / 64);
            try cuda.launch.launch(if (ks2) k.gu_ks2 else k.gu_ks1, .{ .grid = .{ .x = gx, .y = @intCast(pairs) }, .block = .{ .x = 128 } }, s, &a);
        }
        // 3. Rotate FP32 act -> Q8
        {
            var a: cuda.Args = .{};
            a.add(act);
            a.add(pick);
            a.add(layer);
            a.add(sc.aq);
            a.add(sc.asc);
            a.add(sc.azs);
            try cuda.launch.launch(k.rot_act, .{ .grid = .{ .x = @intCast(max_d / 64), .y = @intCast(pairs) }, .block = .{ .x = 32 } }, s, &a);
        }
        // 4. Down -> fp32 y [pairs, H]
        {
            var a: cuda.Args = .{};
            a.add(layer);
            a.add(pick);
            a.add(sc.aq);
            a.add(sc.asc);
            a.add(sc.azs);
            a.add(y);
            const gx: u32 = @intCast(if (ks2) h / 32 else h / 64);
            try cuda.launch.launch(if (ks2) k.down_ks2 else k.down_ks1, .{ .grid = .{ .x = gx, .y = @intCast(pairs) }, .block = .{ .x = 128 } }, s, &a);
        }
    }

    pub fn runPrompt(
        k: *const Kernels,
        s: cuda.Stream,
        layer: LayerArgs,
        xm: u64,
        pick: u64,
        plan: cuda.grouped.Plan,
        max_items: usize,
        act: u64,
        y: u64,
        sc: Scratch,
        rows: usize,
        topk: usize,
    ) !void {
        const pairs = rows * topk;
        const h: usize = @intCast(layer.H);
        const max_d: usize = @intCast(layer.max_d_ff);

        // 1. Rotate BF16 input -> Q8
        if (layer.has_col != 0) {
            var a: cuda.Args = .{};
            a.add(xm);
            a.add(pick);
            a.add(layer);
            a.add(sc.xq);
            a.add(sc.xsc);
            a.add(sc.xzs);
            a.add(@as(i32, @intCast(topk)));
            try cuda.launch.launch(k.rot_bf16_col, .{ .grid = .{ .x = @intCast(h / 64), .y = @intCast(pairs) }, .block = .{ .x = 32 } }, s, &a);
        } else {
            var a: cuda.Args = .{};
            a.add(xm);
            a.add(layer.sign_in);
            a.add(sc.xq);
            a.add(sc.xsc);
            a.add(sc.xzs);
            a.add(layer.H);
            try cuda.launch.launch(k.rot_bf16, .{ .grid = .{ .x = @intCast(h / 64), .y = @intCast(rows) }, .block = .{ .x = 32 } }, s, &a);
        }
        // 2. Tiled Gate + Up + Soft-Capped SwiGLU (up to 8 tokens per expert weight load!)
        {
            var a: cuda.Args = .{};
            a.add(layer);
            a.add(plan.members);
            a.add(plan.items);
            a.add(plan.counts);
            a.add(sc.xq);
            a.add(sc.xsc);
            a.add(sc.xzs);
            a.add(act);
            a.add(@as(i32, @intCast(topk)));
            try cuda.launch.launch(k.gu_prompt, .{ .grid = .{ .x = @intCast(max_d / 64), .y = @intCast(max_items) }, .block = .{ .x = 128 } }, s, &a);
        }
        // 3. Rotate FP32 act -> Q8
        {
            var a: cuda.Args = .{};
            a.add(act);
            a.add(pick);
            a.add(layer);
            a.add(sc.aq);
            a.add(sc.asc);
            a.add(sc.azs);
            try cuda.launch.launch(k.rot_act, .{ .grid = .{ .x = @intCast(max_d / 64), .y = @intCast(pairs) }, .block = .{ .x = 32 } }, s, &a);
        }
        // 4. Tiled Down (up to 8 pairs per expert weight load!) -> fp32 y [pairs, H]
        {
            var a: cuda.Args = .{};
            a.add(layer);
            a.add(plan.members);
            a.add(plan.items);
            a.add(plan.counts);
            a.add(sc.aq);
            a.add(sc.asc);
            a.add(sc.azs);
            a.add(y);
            try cuda.launch.launch(k.down_prompt, .{ .grid = .{ .x = @intCast(h / 64), .y = @intCast(max_items) }, .block = .{ .x = 128 } }, s, &a);
        }
    }
};
