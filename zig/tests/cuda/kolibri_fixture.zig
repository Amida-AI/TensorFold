//! Kolibri-1 on CUDA over the Metal selftest's seeded checkpoints: every row's logits and routes, dumped for Metal.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const kolibri1 = @import("kolibri1");
const check = @import("check.zig");
const Rig = @import("kolibri_layer_tests.zig").Rig;
const Gpu = check.Gpu;

const fwd = kolibri1.forward;
const fixture = kolibri1.fixture;
const Sha256 = std.crypto.hash.sha2.Sha256;

const ids_n = fixture.dump.ids_n;
const chunk = fixture.dump.chunk;

/// `kolibri-fixture OUT REV [skip]`: OUT/<case> checkpoints, A/B logits and routes, OUT/manifest; skip: a missed copy.
pub fn run(gpu: Gpu, out_path: []const u8, rev: []const u8, skip: bool) !void {
    const gpa = gpu.gpa;
    // the full head SHA
    if (rev.len != 40 or std.mem.indexOfNone(u8, rev, "0123456789abcdef") != null) return error.BadRev;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    try std.Io.Dir.cwd().createDirPath(gpu.io, out_path);
    var out = try std.Io.Dir.cwd().openDir(gpu.io, out_path, .{});
    defer out.close(gpu.io);
    var man: std.Io.Writer.Allocating = .init(a);
    const ids = try a.alloc(u32, ids_n);
    var prng = std.Random.DefaultPrng.init(fixture.prompt_seed);
    fixture.prompt(prng.random(), ids, 1024); // every case's vocab; a case reads its first `tokens`
    try man.writer.print("kolibri1-fixture 1\nrev {s}\nids {d} {x:0>16}\n", .{ rev, ids_n, std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(ids)) });
    var bad: usize = 0;
    kolibri1.indexed.keep_picks = true; // every row's picks stay, for the dump
    defer kolibri1.indexed.keep_picks = false;
    for (fixture.dump.cases) |cs| {
        const tokens_n = cs.tokens;
        const singles = cs.singles;
        if (cs.shape.vocab != 1024) return error.VocabChanged;
        try out.createDirPath(gpu.io, cs.name);
        var dir = try out.openDir(gpu.io, cs.name, .{});
        defer dir.close(gpu.io);
        const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ out_path, cs.name });
        try fixture.write(gpa, gpu.io, dir, cs.shape);
        const digest = try fixture.digest(gpa, gpu.io, path, dir);
        try man.writer.print("case {s} {s}\n", .{ cs.name, &std.fmt.bytesToHex(digest, .lower) });
        var rig: Rig = undefined;
        try rig.init(gpu, path, null, @max(1024, tokens_n), 2, tokens_n);
        defer rig.deinit();
        const c = rig.m.c;
        const slots = c.top_k + 1;
        const routes_len = c.layers * tokens_n * slots;
        var routes = try cuda.DeviceBuffer.alloc(gpu.d, routes_len * 4);
        defer routes.free();
        const poison = try a.alloc(u32, routes_len);
        @memset(poison, fixture.poison);
        const logits = try a.alloc(f32, tokens_n * c.vocab);
        const picks = try a.alloc(u32, routes_len);
        const cap = if (rig.m.ix) |x| x.cap else tokens_n; // rows from `cap` on: their indexed layers' picks dumped
        const k = if (rig.m.ix) |x| x.p.topk else 0;
        const top = try a.alloc(i32, c.layers * (tokens_n - cap) * k);
        for ([_][]const u8{ "A", "B" }, 0..) |arm, slot| {
            try routes.upload(0, std.mem.sliceAsBytes(poison)); // fresh per arm: a missed copy shows as poison
            @memset(logits, std.math.nan(f32));
            @memset(top, -1);
            var at: usize = 0;
            while (at < tokens_n) {
                const n: usize = if (slot == 0) tokens_n else if (at < singles) chunk else 1;
                // skip, the missing-copy control: B's last row runs without its route copy, so the run must fail
                rig.m.routes = if (skip and slot == 1 and at + n == tokens_n) null else .{ .buf = routes.ptr, .rows = tokens_n, .at = at };
                const rows = try a.alloc(usize, n);
                for (rows, 0..) |*x, i| x.* = i;
                try rig.m.forward(rig.ops(), &.{.{ .slot = slot, .p0 = at, .tokens = ids[at..][0..n] }}, at < singles or slot == 0, rows, rig.logits.ptr);
                try rig.s.synchronize();
                try rig.logits.download(0, std.mem.sliceAsBytes(logits[at * c.vocab ..][0 .. n * c.vocab]));
                if (rig.m.ix) |x| if (at + n > cap) for (0..c.layers) |i| if (x.top[i] != 0) {
                    const from = cap -| at; // this call's first row past the capacity
                    const dst = top[(i * (tokens_n - cap) + at + from - cap) * k ..][0 .. (n - from) * k];
                    try cuda.memory.download(gpu.d, x.top[i] + from * k * 4, std.mem.sliceAsBytes(dst));
                };
                at += n;
            }
            rig.m.routes = null;
            try routes.download(0, std.mem.sliceAsBytes(picks));
            const tokens = try a.alloc(u32, tokens_n);
            const nonfinite = fixture.argmaxRows(logits, c.vocab, tokens);
            const wrong = fixture.badRoute(picks, tokens_n, c.top_k, c.experts, c.dense[0..c.layers]);
            if (nonfinite) |r| std.debug.print("FAIL kolibri1 fixture {s} {s}: row {d}'s logits are not all finite\n", .{ cs.name, arm, r });
            if (wrong) |w| std.debug.print("FAIL kolibri1 fixture {s} {s}: layer {d} row {d} is not a route: {any}\n", .{ cs.name, arm, w.layer, w.row, picks[(w.layer * tokens_n + w.row) * slots ..][0..slots] });
            if (nonfinite != null or wrong != null) bad += 1;
            // .logits fp32 [row][vocab], .routes u32 [layer][row][slot], .top i32 [layer][row - cap][topk]
            const kinds = [_][]const u8{ "logits", "routes", "top" };
            const data = [_][]const u8{ std.mem.sliceAsBytes(logits), std.mem.sliceAsBytes(picks), std.mem.sliceAsBytes(top) };
            for (kinds[0..if (top.len > 0) 3 else 2], data[0..if (top.len > 0) 3 else 2]) |kind, bytes| {
                const name = try std.fmt.allocPrint(a, "{s}-{s}.{s}", .{ cs.name, arm, kind });
                try out.writeFile(gpu.io, .{ .sub_path = name, .data = bytes });
                var h: [32]u8 = undefined;
                Sha256.hash(bytes, &h, .{});
                try man.writer.print("file {s} {d} {s}\n", .{ name, bytes.len, &std.fmt.bytesToHex(h, .lower) });
            }
            std.debug.print("RESULT kolibri1 fixture {s} {s}: {d} rows, {d} layers of routes, tokens hash {x:0>16}\n", .{ cs.name, arm, tokens_n, c.layers, std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(tokens)) });
        }
    }
    bad += try fp4Rows(gpu, a, out, &man.writer);
    bad += try @import("kolibri_fixture_sel.zig").run(gpu, a, out, &man.writer);
    try out.writeFile(gpu.io, .{ .sub_path = "manifest", .data = man.written() });
    try check.expect(bad == 0, "kolibri1 fixture: {d} arms with a non-finite row or an unwritten or invalid route", .{bad});
    check.pass("kolibri1 fixture: {d} checkpoints, A and B, every row's logits finite and every route written and valid, in {s}", .{ fixture.dump.cases.len, out_path });
}

/// core nvfp4_round.hazards rows through tf_nvfp4_round_kv into nvfp4.out, the bytes Metal must equal; 1 if off rule.
fn fp4Rows(gpu: Gpu, a: std.mem.Allocator, out: std.Io.Dir, man: *std.Io.Writer) !usize {
    const n = fixture.dump.fp4_rows;
    const w = fixture.dump.fp4_width;
    const rows = try a.alloc(u16, n * w);
    var prng = std.Random.DefaultPrng.init(fixture.dump.fp4_seed);
    core.nvfp4_round.hazards(prng.random(), rows);
    const want = try a.dupe(u16, rows);
    core.nvfp4_round.roundBf16(want);
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var k = try cuda.nvfp4_round.Nvfp4Round.load(gpu.d);
    defer k.unload();
    var kb = try cuda.DeviceBuffer.alloc(gpu.d, rows.len * 2); // the rows as K and again as V
    defer kb.free();
    var vb = try cuda.DeviceBuffer.alloc(gpu.d, rows.len * 2);
    defer vb.free();
    try kb.upload(0, std.mem.sliceAsBytes(rows));
    try vb.upload(0, std.mem.sliceAsBytes(rows));
    try k.kv(s, kb.ptr, vb.ptr, n, w, 0, 0, 0, 0, 0);
    try s.synchronize();
    const v = try a.alloc(u16, rows.len);
    try kb.download(0, std.mem.sliceAsBytes(rows));
    try vb.download(0, std.mem.sliceAsBytes(v));
    var off: usize = 0;
    for (rows, v, want) |x, y, z| off += @intFromBool(!core.nvfp4_round.same(x, z) or x != y);
    const bytes = std.mem.sliceAsBytes(rows);
    try out.writeFile(gpu.io, .{ .sub_path = "nvfp4.out", .data = bytes });
    var h: [32]u8 = undefined;
    Sha256.hash(bytes, &h, .{});
    try man.print("file nvfp4.out {d} {s}\n", .{ bytes.len, &std.fmt.bytesToHex(h, .lower) });
    std.debug.print("RESULT kolibri1 fixture nvfp4: {d} rows of {d}, {d} values off core's rule\n", .{ n, w, off });
    return @intFromBool(off != 0);
}
