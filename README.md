# streamer-rs

[![CI](https://github.com/Sreyas-Sreelal/streamer-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/Sreyas-Sreelal/streamer-rs/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/omp-streamer.svg)](https://crates.io/crates/omp-streamer)
[![docs.rs](https://docs.rs/omp-streamer/badge.svg)](https://docs.rs/omp-streamer)
[![GitHub Release](https://img.shields.io/github/v/release/Sreyas-Sreelal/streamer-rs)](https://github.com/Sreyas-Sreelal/streamer-rs/releases)
[![License: GPL-3.0-only](https://img.shields.io/badge/License-GPL--3.0--only-blue.svg)](LICENSE)

A native Rust streamer crate for `open.mp` (`omprs`) gamemodes, built directly on top of [`omp`](https://crates.io/crates/omp) with zero extra runtime dependencies.

## Features

- **8 Dynamic Item Types**
  - **Dynamic Objects** (`DynamicObjectId`): spatial grid streaming, priority + distance eviction, server-side movement (`move_dynamic_object` / `stop_dynamic_object`), 16 material/text slots, and attachments to vehicles, players, or other dynamic objects.
  - **Dynamic Areas** (`DynamicAreaId`): `Circle`, `Cylinder`, `Sphere`, `Rectangle`, `Cuboid`, and `Polygon` with multi-cell 2D AABB indexing, enter/leave callbacks ordered by priority, and entity attachments.
  - **Dynamic 3D Text Labels** (`DynamicTextLabelId`): per-player `1024` limit, live text/color updates, and player/vehicle attachments.
  - **Dynamic Map Icons** (`DynamicMapIconId`): managed `0..100` client icon slot allocator.
  - **Dynamic Checkpoints & Race Checkpoints** (`DynamicCheckpointId`, `DynamicRaceCheckpointId`): single-slot active selection with enter/leave callbacks.
  - **Dynamic Pickups & Actors** (`DynamicPickupId`, `DynamicActorId`): global server pool management (`4096` pickups, `900` actors), per-player pickup visibility filtering, and live actor animations.
- **Typed Generational Handles:** `Handle<Tag>` prevents stale-ID / cross-type bugs.
- **Zero-Alloc Common Filters:** `Filter<i32>` supports `All`, `Single`, or `Many(HashSet<i32>)` with `From<i32>`, `From<[i32; N]>`, `From<Option<i32>>`, and `From<Vec<i32>>`.
- **Per-Item Custom Data:** Attach `set_extra_id` (`i32`) or arbitrary `'static` Rust values via `set_extra` / `with_extra` to any item handle, automatically cleaned up on destroy.
- **Per-Player Item Toggles & Pre-Streaming:** Hide or reveal individual items or entire [`ItemType`] categories per player (`toggle_item`, `toggle_all_items`), and pre-stream at explicit teleport destinations (`update_for_player_at`).
- **Re-Entrancy Safe `omp::register!` Integration:** Internal `RefCell` borrows are dropped before dispatching [`StreamerEvents`] callbacks, so callbacks can freely call back into `Streamer`.
- **Round-Robin Tick Budgeting:** Configure `StreamerConfig::max_players_per_tick` to bound per-tick work on high-population servers.

## Installation

Add `omp` and `omp-streamer` to your gamemode `Cargo.toml`:

```toml
[lib]
crate-type = ["cdylib"]

[dependencies]
omp = "2.2"
omp-streamer = "0.1" # or { git = "https://github.com/Sreyas-Sreelal/streamer-rs" }
```

## Quick Start

```rust
use omp::{events::Events, main, register, types::vector::Vector3};
use omp_streamer::{DynamicObjectId, DynamicObjectSpec, Streamer, StreamerEvents};

struct MyGameMode {
    streamer: Option<Streamer>,
}

impl Events for MyGameMode {}

impl StreamerEvents for MyGameMode {
    fn on_dynamic_object_moved(&mut self, _object: DynamicObjectId) {
        // Safe to call back into `self.streamer` here.
    }
}

#[main]
pub fn game_main() {
    let gm = register!(MyGameMode { streamer: None });
    let streamer = Streamer::init(&gm);

    let obj = streamer.create_dynamic_object(
        DynamicObjectSpec::new(1337, Vector3::new(1481.0, -1740.0, 14.0), Vector3::default())
            .stream_distance(250.0)
            .worlds(0),
    );
    streamer.set_extra_id(obj, 42);

    gm.borrow_mut().streamer = Some(streamer);
}
```

## Configuration (`StreamerConfig`)

Customize defaults via `Streamer::builder().config(StreamerConfig { ... }).listener(&gm).build()`:

| Field | Default | Purpose |
| :--- | :--- | :--- |
| `cell_size` | `200.0` | Spatial grid cell width/height in GTA world units |
| `large_radius_threshold` | `400.0` | Items exceeding this radius move to a global fallback bucket |
| `max_objects_per_player` | `500` | Per-player streamed object cap |
| `max_text_labels_per_player` | `1024` | Per-player streamed 3D text label cap |
| `max_map_icons_per_player` | `100` | Per-player map icon slot cap (`0..100`) |
| `max_pickups` | `4096` | Global server pickup pool cap |
| `max_actors` | `900` | Global server actor pool cap |
| `max_players_per_tick` | `None` | Optional round-robin cap on due players updated per tick |
| `update_interval` | `50ms` | Minimum cadence between automatic per-player updates |

## Example Gamemode, Docs, & Testing

See [examples/basic/src/lib.rs](examples/basic/src/lib.rs) for a complete `cdylib` gamemode demonstrating objects, movement, material text, attachments, areas, 3D labels, map icons, checkpoints, pickups, and actors.

```bash
# Run offline unit tests
cargo test --workspace --offline

# Generate rustdoc HTML
cargo doc --no-deps --open --offline

# Build the 32-bit open.mp component DLL
cargo build -p basic-gamemode --target i686-pc-windows-msvc
```

### Upstream `omp-gdk` Notes
- `streamer-rs` keys `PlayerObject`s by raw pointer handle (`get_handle() as usize`), avoiding `omp-gdk 2.2.0`'s unloaded `PlayerObject_GetID`.
- In `omp-gdk 2.2.0`, `Player::disable_player_race_checkpoint` calls `Checkpoint_Disable` instead of `RaceCheckpoint_Disable` upstream.
