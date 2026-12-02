//! Inkling 2 Small (model_type "inkling2", GGUF TQ mixed k=1/k=2 trellis) behind the native CUDA registry.
const std = @import("std");
const cuda = @import("cuda");
const mini_native = @import("mini_native.zig");
const small_gguf = @import("small_gguf.zig");

pub const model_type = "inkling2";
pub const formats: []const []const u8 = &.{"gguf-tq"};
pub const default_context = mini_native.default_context;
pub const default_image_tokens = mini_native.default_image_tokens;
pub const max_segments = mini_native.max_segments;
pub const prompt_rows = mini_native.prompt_rows;
pub const takes_drafter = mini_native.takes_drafter;
pub const explains_open = mini_native.explains_open;
pub const snap_lookahead = mini_native.snap_lookahead;
pub const Room = mini_native.Room;
pub const Options = mini_native.Options;
pub const Loaded = mini_native.Loaded;

pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, o: Options) !Loaded {
    return mini_native.openWith(small_gguf.load, "Inkling 2 Small", gpa, io, ctx, dir, kernels, o);
}

pub const openDrafter = mini_native.openDrafter;
pub const snap_bytes = mini_native.snap_bytes;
pub const snap_save = mini_native.snap_save;
pub const snap_restore = mini_native.snap_restore;
pub const snap_drop = mini_native.snap_drop;
pub const fits = mini_native.fits;
pub const explain = mini_native.explain;
