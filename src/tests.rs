use std::collections::HashMap;
use std::time::{Duration, Instant};

use omp::checkpoint::RaceCheckpointType;
use omp::objects::{ObjectMaterialSize, ObjectMaterialTextAlign};
use omp::types::animationdata::AnimationData;
use omp::types::colour::Colour;
use omp::types::vector::{Vector2, Vector3};

use crate::arena::Arena;
use crate::dynamic_area::{AreaShape, DynamicAreaSpec};
use crate::engine::{AreaTransition, PlayerContext, StreamBackend, StreamerConfig, StreamerCore};
use crate::extra::ItemType;
use crate::filter::Filter;
use crate::items::{
    DynamicActorSpec, DynamicCheckpointSpec, DynamicMapIconSpec, DynamicPickupSpec,
    DynamicRaceCheckpointSpec, DynamicTextLabelSpec,
};
use crate::object::{AttachmentTarget, DynamicObjectSpec, ObjectMaterial};
use crate::spatial::{SpatialAabbGrid2D, SpatialGrid2D};

enum TestTag {}

#[derive(Default)]
struct MockBackend {
    players: HashMap<i32, PlayerContext>,
    vehicles: HashMap<i32, Vector3>,
    next_engine_id: i32,
    live_objects: HashMap<(i32, i32), (DynamicObjectSpec, bool)>,
    live_materials: HashMap<(i32, i32), Vec<(i32, ObjectMaterial)>>,
    live_attachments: HashMap<(i32, i32), String>,
    live_labels: HashMap<(i32, i32), (Colour, String)>,
    live_map_icons: HashMap<(i32, i32), Vector3>,
    live_checkpoints: HashMap<i32, Vector3>,
    live_race_checkpoints: HashMap<i32, (RaceCheckpointType, Vector3, Vector3)>,
    live_pickups: HashMap<i32, (DynamicPickupSpec, HashMap<i32, bool>)>,
    live_actors: HashMap<i32, (DynamicActorSpec, Option<AnimationData>)>,
    peak_live_per_player: HashMap<i32, usize>,
    ops_log: Vec<String>,
}

impl MockBackend {
    fn set_player(&mut self, id: i32, pos: Vector3, world: i32, interior: i32) {
        self.players.insert(
            id,
            PlayerContext {
                id,
                pos,
                world,
                interior,
            },
        );
    }

    fn live_count(&self, player_id: i32) -> usize {
        self.live_objects
            .keys()
            .filter(|&&(pid, _)| pid == player_id)
            .count()
    }
}

impl StreamBackend for MockBackend {
    type PlayerHandle = i32;
    type ObjectHandle = (i32, i32);
    type TextLabelHandle = (i32, i32);
    type PickupHandle = i32;
    type ActorHandle = i32;

    fn player_context(&self, player: Self::PlayerHandle) -> PlayerContext {
        self.players[&player]
    }

    fn vehicle_pos(&self, vehicle_id: i32) -> Option<Vector3> {
        self.vehicles.get(&vehicle_id).copied()
    }

    fn player_pos(&self, player_id: i32) -> Option<Vector3> {
        self.players.get(&player_id).map(|p| p.pos)
    }

    fn create_player_object(
        &mut self,
        player: Self::PlayerHandle,
        spec: &DynamicObjectSpec,
    ) -> Option<(Self::ObjectHandle, usize)> {
        self.next_engine_id += 1;
        let eid = self.next_engine_id;
        self.live_objects
            .insert((player, eid), (spec.clone(), false));
        let count = self.live_count(player);
        let peak = self.peak_live_per_player.entry(player).or_insert(0);
        *peak = (*peak).max(count);
        self.ops_log.push(format!("create:{player}:{eid}"));
        Some(((player, eid), eid as usize))
    }

    fn destroy_player_object(
        &mut self,
        player: Self::PlayerHandle,
        obj: Self::ObjectHandle,
    ) -> bool {
        self.ops_log.push(format!("destroy:{player}:{}", obj.1));
        self.live_materials.remove(&obj);
        self.live_attachments.remove(&obj);
        self.live_objects.remove(&obj).is_some()
    }

    fn update_player_object_transform(
        &mut self,
        obj: &Self::ObjectHandle,
        pos: Vector3,
        rot: Vector3,
    ) {
        if let Some((spec, _)) = self.live_objects.get_mut(obj) {
            spec.pos = pos;
            spec.rot = rot;
        }
        self.ops_log.push(format!("update:{}:{}", obj.0, obj.1));
    }

    fn set_player_object_no_camera_collision(&mut self, obj: &Self::ObjectHandle) {
        if let Some((_, nocam)) = self.live_objects.get_mut(obj) {
            *nocam = true;
        }
    }

    fn move_player_object(
        &mut self,
        obj: &Self::ObjectHandle,
        target_pos: Vector3,
        speed: f32,
        target_rot: Vector3,
    ) {
        self.ops_log.push(format!(
            "move:{}:{}:{:.1},{:.1},{:.1}@{speed:.1}:{:.1}",
            obj.0, obj.1, target_pos.x, target_pos.y, target_pos.z, target_rot.z
        ));
    }

    fn stop_player_object(&mut self, obj: &Self::ObjectHandle) {
        self.ops_log.push(format!("stop:{}:{}", obj.0, obj.1));
    }

    fn set_player_object_material(
        &mut self,
        obj: &Self::ObjectHandle,
        index: i32,
        material: &ObjectMaterial,
    ) {
        let slots = self.live_materials.entry(*obj).or_default();
        if let Some((_, existing)) = slots.iter_mut().find(|(i, _)| *i == index) {
            *existing = material.clone();
        } else {
            slots.push((index, material.clone()));
        }
    }

    fn attach_player_object_to_vehicle(
        &mut self,
        obj: &Self::ObjectHandle,
        vehicle_id: i32,
        _offset: Vector3,
        _rot: Vector3,
    ) -> bool {
        self.live_attachments
            .insert(*obj, format!("vehicle:{vehicle_id}"));
        true
    }

    fn attach_player_object_to_player(
        &mut self,
        obj: &Self::ObjectHandle,
        player_id: i32,
        _offset: Vector3,
        _rot: Vector3,
    ) -> bool {
        self.live_attachments
            .insert(*obj, format!("player:{player_id}"));
        true
    }

    fn attach_player_object_to_object(
        &mut self,
        obj: &Self::ObjectHandle,
        parent: &Self::ObjectHandle,
        _offset: Vector3,
        _rot: Vector3,
    ) -> bool {
        self.live_attachments
            .insert(*obj, format!("object:{}", parent.1));
        true
    }

    fn create_player_text_label(
        &mut self,
        player: Self::PlayerHandle,
        spec: &DynamicTextLabelSpec,
    ) -> Option<Self::TextLabelHandle> {
        self.next_engine_id += 1;
        let lid = (player, self.next_engine_id);
        self.live_labels
            .insert(lid, (spec.colour, spec.text.clone()));
        Some(lid)
    }

    fn destroy_player_text_label(
        &mut self,
        _player: Self::PlayerHandle,
        label: Self::TextLabelHandle,
    ) -> bool {
        self.live_labels.remove(&label).is_some()
    }

    fn update_player_text_label(
        &mut self,
        label: &Self::TextLabelHandle,
        colour: Colour,
        text: &str,
    ) {
        if let Some(entry) = self.live_labels.get_mut(label) {
            *entry = (colour, text.to_string());
        }
    }

    fn set_player_map_icon(
        &mut self,
        player: Self::PlayerHandle,
        slot: i32,
        spec: &DynamicMapIconSpec,
    ) -> bool {
        self.live_map_icons.insert((player, slot), spec.pos);
        true
    }

    fn remove_player_map_icon(&mut self, player: Self::PlayerHandle, slot: i32) -> bool {
        self.live_map_icons.remove(&(player, slot)).is_some()
    }

    fn set_player_checkpoint(
        &mut self,
        player: Self::PlayerHandle,
        spec: &DynamicCheckpointSpec,
    ) -> bool {
        self.live_checkpoints.insert(player, spec.pos);
        true
    }

    fn disable_player_checkpoint(&mut self, player: Self::PlayerHandle) -> bool {
        self.live_checkpoints.remove(&player).is_some()
    }

    fn set_player_race_checkpoint(
        &mut self,
        player: Self::PlayerHandle,
        spec: &DynamicRaceCheckpointSpec,
    ) -> bool {
        self.live_race_checkpoints
            .insert(player, (spec.cp_type, spec.pos, spec.next_pos));
        true
    }

    fn disable_player_race_checkpoint(&mut self, player: Self::PlayerHandle) -> bool {
        self.live_race_checkpoints.remove(&player).is_some()
    }

    fn create_pickup(&mut self, spec: &DynamicPickupSpec) -> Option<(Self::PickupHandle, usize)> {
        self.next_engine_id += 1;
        let pid = self.next_engine_id;
        self.live_pickups
            .insert(pid, (spec.clone(), HashMap::new()));
        Some((pid, pid as usize))
    }

    fn destroy_pickup(&mut self, pickup: Self::PickupHandle) -> bool {
        self.live_pickups.remove(&pickup).is_some()
    }

    fn set_pickup_visible_for_player(
        &mut self,
        pickup: &Self::PickupHandle,
        player: Self::PlayerHandle,
        visible: bool,
    ) {
        if let Some((_, vis)) = self.live_pickups.get_mut(pickup) {
            vis.insert(player, visible);
        }
    }

    fn create_actor(&mut self, spec: &DynamicActorSpec) -> Option<(Self::ActorHandle, usize)> {
        self.next_engine_id += 1;
        let aid = self.next_engine_id;
        self.live_actors
            .insert(aid, (spec.clone(), spec.animation.clone()));
        Some((aid, aid as usize))
    }

    fn destroy_actor(&mut self, actor: Self::ActorHandle) -> bool {
        self.live_actors.remove(&actor).is_some()
    }

    fn apply_actor_animation(
        &mut self,
        actor: &Self::ActorHandle,
        animation: Option<&AnimationData>,
    ) {
        if let Some((_, anim)) = self.live_actors.get_mut(actor) {
            *anim = animation.cloned();
        }
    }
}

#[test]
fn arena_aba_and_freelist_reuse() {
    let mut arena: Arena<TestTag, &str> = Arena::new();
    let h1 = arena.insert("first");
    let h2 = arena.insert("second");
    assert_eq!(arena.len(), 2);
    assert_eq!(arena.get(h1), Some(&"first"));

    assert_eq!(arena.remove(h1), Some("first"));
    assert_eq!(arena.remove(h1), None);
    assert_eq!(arena.get(h1), None);
    assert_eq!(arena.len(), 1);

    let h3 = arena.insert("reused");
    assert_eq!(arena.get(h3), Some(&"reused"));
    assert_eq!(arena.get(h1), None); // stale handle must fail after slot reuse
    assert_eq!(arena.get(h2), Some(&"second"));
}

#[test]
fn filter_transitions_and_matching() {
    let mut f: Filter<i32> = Filter::All;
    assert!(f.matches(&0));
    assert!(f.matches(&42));

    f.add(5);
    assert_eq!(f, Filter::Single(5));
    assert!(f.matches(&5));
    assert!(!f.matches(&0));

    f.add(9);
    assert!(f.matches(&5));
    assert!(f.matches(&9));
    assert!(!f.matches(&1));

    assert!(f.remove(&5));
    assert_eq!(f, Filter::Single(9));
    assert!(f.remove(&9));
    assert_eq!(f, Filter::All);

    assert_eq!(Filter::from_samp_id(-1), Filter::All);
    assert_eq!(Filter::from_samp_id(3), Filter::Single(3));
}

#[test]
fn spatial_grid_queries_and_updates() {
    let mut grid = SpatialGrid2D::new(100.0, 250.0);
    grid.insert(1_u32, 10.0, 10.0, 50.0);
    grid.insert(2_u32, 195.0, 10.0, 50.0);
    grid.insert(3_u32, -2500.0, 2500.0, 300.0); // exceeds threshold -> global

    let mut out = Vec::new();
    grid.query_point(0.0, 0.0, &mut out);
    assert!(out.contains(&1));
    assert!(out.contains(&3));
    assert!(!out.contains(&2));

    // Move item 2 close to origin
    grid.update(2_u32, 20.0, 20.0, 50.0);
    out.clear();
    grid.query_point(0.0, 0.0, &mut out);
    assert!(out.contains(&2));

    assert!(grid.remove(3_u32));
    assert_eq!(grid.len(), 2);
    out.clear();
    grid.query_point(0.0, 0.0, &mut out);
    assert!(!out.contains(&3));
}

#[test]
fn streams_by_distance_priority_and_evicts_before_create() {
    let mut backend = MockBackend::default();
    backend.set_player(0, Vector3::new(0.0, 0.0, 0.0), 0, 0);

    let config = StreamerConfig {
        max_objects_per_player: 2,
        update_interval: Duration::from_millis(50),
        ..Default::default()
    };
    let mut core = StreamerCore::new(config, backend);
    let t0 = Instant::now();
    core.on_player_connect(0, 0);

    let near = core.create_object(
        DynamicObjectSpec::new(1001, Vector3::new(10.0, 0.0, 0.0), Vector3::default())
            .stream_distance(100.0)
            .priority(0)
            .no_camera_collision(true),
    );
    let mid = core.create_object(
        DynamicObjectSpec::new(1002, Vector3::new(50.0, 0.0, 0.0), Vector3::default())
            .stream_distance(100.0)
            .priority(0),
    );
    let far_high_prio = core.create_object(
        DynamicObjectSpec::new(1003, Vector3::new(90.0, 0.0, 0.0), Vector3::default())
            .stream_distance(100.0)
            .priority(10),
    );

    core.tick_at(t0);
    assert_eq!(core.streamed_object_count_for(0), 2);
    assert!(core.is_object_streamed_for(0, far_high_prio));
    assert!(core.is_object_streamed_for(0, near));
    assert!(!core.is_object_streamed_for(0, mid));

    // Raise `mid` priority above `near` and ensure eviction happens BEFORE creation.
    core.set_object_priority(mid, 20);
    core.tick_at(t0 + Duration::from_millis(60));

    assert!(core.is_object_streamed_for(0, mid));
    assert!(core.is_object_streamed_for(0, far_high_prio));
    assert!(!core.is_object_streamed_for(0, near));
    assert_eq!(core.backend().peak_live_per_player[&0], 2);
}

#[test]
fn filters_updates_recreate_and_destroy_sync() {
    let mut backend = MockBackend::default();
    backend.set_player(7, Vector3::new(0.0, 0.0, 0.0), 1, 2);

    let mut core = StreamerCore::new(StreamerConfig::default(), backend);
    let t0 = Instant::now();
    core.on_player_connect(7, 7);

    let obj = core.create_object(
        DynamicObjectSpec::new(1337, Vector3::new(5.0, 5.0, 5.0), Vector3::default())
            .worlds(1)
            .interiors(2)
            .players(7),
    );

    core.tick_at(t0);
    assert!(core.is_object_streamed_for(7, obj));
    let first_engine_id = core.get_player_engine_object(7, obj).unwrap().1;

    // Position update keeps the same engine object and updates its transform.
    core.set_object_pos(obj, Vector3::new(8.0, 5.0, 5.0));
    core.tick_at(t0 + Duration::from_millis(100));
    assert_eq!(
        core.get_player_engine_object(7, obj).unwrap().1,
        first_engine_id
    );
    assert_eq!(
        core.backend().live_objects[&(7, first_engine_id)].0.pos,
        Vector3::new(8.0, 5.0, 5.0)
    );

    // Model change forces destroy + recreate.
    core.set_object_model(obj, 1999);
    core.tick_at(t0 + Duration::from_millis(200));
    let second_engine_id = core.get_player_engine_object(7, obj).unwrap().1;
    assert_ne!(first_engine_id, second_engine_id);

    // Destroying dynamic object immediately frees engine object.
    assert!(core.destroy_object(obj));
    assert!(!core.is_object_streamed_for(7, obj));
    assert_eq!(core.backend().live_count(7), 0);
}

#[test]
fn moving_object_interpolates_streams_late_joiners_and_fires_arrival() {
    let mut backend = MockBackend::default();
    backend.set_player(0, Vector3::new(0.0, 0.0, 0.0), 0, 0);
    // Player 1 waits far away near the destination.
    backend.set_player(1, Vector3::new(500.0, 0.0, 0.0), 0, 0);

    let config = StreamerConfig {
        update_interval: Duration::from_millis(50),
        ..Default::default()
    };
    let mut core = StreamerCore::new(config, backend);
    let t0 = Instant::now();
    core.on_player_connect(0, 0);
    core.on_player_connect(1, 1);

    let obj = core.create_object(
        DynamicObjectSpec::new(
            1685,
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(0.0, 0.0, 0.0),
        )
        .stream_distance(150.0),
    );

    // Stream in for player 0 before starting move.
    core.tick_at(t0);
    assert!(core.is_object_streamed_for(0, obj));
    assert!(!core.is_object_streamed_for(1, obj));

    // Move 500 units along +X at 100 units/s => 5.0 seconds.
    let dur = core
        .move_object(
            obj,
            Vector3::new(500.0, 0.0, 0.0),
            100.0,
            Some(Vector3::new(0.0, 0.0, 180.0)),
            t0,
        )
        .expect("valid move");
    assert_eq!(dur, Duration::from_secs(5));
    assert!(core.is_object_moving(obj));

    // At t = 2.5s, object is halfway (x = 250, rot.z = 90) and out of player 0's range.
    let finished_mid = core.tick_at(t0 + Duration::from_millis(2500));
    assert!(finished_mid.moved_objects.is_empty());
    let spec_mid = core.get_object_spec(obj).unwrap();
    assert!((spec_mid.pos.x - 250.0).abs() < 1e-3);
    assert!((spec_mid.rot.z - 90.0).abs() < 1e-3);
    assert!(!core.is_object_streamed_for(0, obj));

    // At t = 4.0s (x = 400), player 1 at x = 500 comes within stream_distance=150!
    // Player 1 should create it at x=400 and immediately receive move_player_object to x=500.
    core.tick_at(t0 + Duration::from_secs(4));
    assert!(core.is_object_streamed_for(1, obj));
    let p1_engine = *core.get_player_engine_object(1, obj).unwrap();
    assert!((core.backend().live_objects[&p1_engine].0.pos.x - 400.0).abs() < 1e-3);
    assert!(core
        .backend()
        .ops_log
        .iter()
        .any(|op| op.starts_with(&format!("move:1:{}:500.0,0.0,0.0@100.0", p1_engine.1))));

    // At t = 5.0s, arrival fires once and snaps to target_pos.
    let finished_end = core.tick_at(t0 + Duration::from_secs(5));
    assert_eq!(finished_end.moved_objects, vec![obj]);
    assert!(!core.is_object_moving(obj));
    assert_eq!(
        core.get_object_spec(obj).unwrap().pos,
        Vector3::new(500.0, 0.0, 0.0)
    );
}

#[test]
fn stop_object_halts_mid_flight_and_syncs_client() {
    let mut backend = MockBackend::default();
    backend.set_player(0, Vector3::new(0.0, 0.0, 0.0), 0, 0);

    let mut core = StreamerCore::new(StreamerConfig::default(), backend);
    let t0 = Instant::now();
    core.on_player_connect(0, 0);

    let obj = core.create_object(
        DynamicObjectSpec::new(1337, Vector3::new(0.0, 0.0, 0.0), Vector3::default())
            .stream_distance(200.0),
    );
    core.tick_at(t0);

    core.move_object(obj, Vector3::new(100.0, 0.0, 0.0), 50.0, None, t0)
        .unwrap();
    core.tick_at(t0 + Duration::from_secs(1)); // halfway => x = 50

    assert!(core.stop_object(obj));
    assert!(!core.is_object_moving(obj));
    assert!(!core.stop_object(obj));

    let p0_engine = *core.get_player_engine_object(0, obj).unwrap();
    assert!((core.backend().live_objects[&p0_engine].0.pos.x - 50.0).abs() < 1e-3);
    assert!(core
        .tick_at(t0 + Duration::from_secs(5))
        .moved_objects
        .is_empty());
}

#[test]
fn materials_applied_live_and_across_restream() {
    let mut backend = MockBackend::default();
    backend.set_player(0, Vector3::new(0.0, 0.0, 0.0), 0, 0);

    let mut core = StreamerCore::new(StreamerConfig::default(), backend);
    let t0 = Instant::now();
    core.on_player_connect(0, 0);

    let obj = core.create_object(
        DynamicObjectSpec::new(19477, Vector3::new(10.0, 0.0, 0.0), Vector3::default())
            .stream_distance(100.0),
    );
    core.tick_at(t0);

    let text_mat = ObjectMaterial::Text {
        text: "Hello".to_string(),
        size: ObjectMaterialSize::Size256x128,
        font_face: "Arial".to_string(),
        font_size: 24,
        bold: true,
        font_colour: Colour::from_rgba(0xFFFFFFFF),
        background_colour: Colour::from_rgba(0x000000FF),
        alignment: ObjectMaterialTextAlign::Center,
    };
    assert!(core.set_object_material(obj, 0, text_mat.clone()));
    assert!(!core.set_object_material(obj, 16, text_mat.clone())); // out of range

    let e1 = *core.get_player_engine_object(0, obj).unwrap();
    assert_eq!(
        core.backend().live_materials[&e1],
        vec![(0, text_mat.clone())]
    );

    // Walk away and come back: material must be re-applied on fresh PlayerObject.
    let mut core = core;
    core.set_object_pos(obj, Vector3::new(500.0, 0.0, 0.0));
    core.tick_at(t0 + Duration::from_secs(1));
    assert!(!core.is_object_streamed_for(0, obj));

    core.set_object_pos(obj, Vector3::new(10.0, 0.0, 0.0));
    core.tick_at(t0 + Duration::from_secs(2));
    let e2 = *core.get_player_engine_object(0, obj).unwrap();
    assert_eq!(core.backend().live_materials[&e2], vec![(0, text_mat)]);

    // Removing material triggers recreate without that material.
    assert!(core.remove_object_material(obj, 0));
    core.tick_at(t0 + Duration::from_secs(3));
    let e3 = *core.get_player_engine_object(0, obj).unwrap();
    assert!(!core.backend().live_materials.contains_key(&e3));
}

#[test]
fn object_attachments_track_parent_and_reject_cycles() {
    let mut backend = MockBackend::default();
    backend.set_player(0, Vector3::new(0.0, 0.0, 0.0), 0, 0);
    backend.vehicles.insert(42, Vector3::new(20.0, 0.0, 0.0));

    let mut core = StreamerCore::new(StreamerConfig::default(), backend);
    let t0 = Instant::now();
    core.on_player_connect(0, 0);

    let parent = core.create_object(
        DynamicObjectSpec::new(1337, Vector3::new(500.0, 0.0, 0.0), Vector3::default())
            .stream_distance(100.0),
    );
    let child = core.create_object(
        DynamicObjectSpec::new(1338, Vector3::new(500.0, 0.0, 0.0), Vector3::default())
            .stream_distance(100.0),
    );

    assert!(core.attach_object_to_vehicle(
        parent,
        42,
        Vector3::new(0.0, 0.0, 1.0),
        Vector3::default()
    ));
    assert!(core.attach_object_to_object(
        child,
        parent,
        Vector3::new(0.0, 0.0, 2.0),
        Vector3::default()
    ));
    // Cycles must be rejected.
    assert!(!core.attach_object_to_object(parent, child, Vector3::default(), Vector3::default()));
    assert!(!core.attach_object_to_object(parent, parent, Vector3::default(), Vector3::default()));

    // Tick propagates vehicle -> parent -> child at (20, 0, 0) and streams both for player 0!
    core.tick_at(t0);
    assert!(core.is_object_streamed_for(0, parent));
    assert!(core.is_object_streamed_for(0, child));

    let pe = *core.get_player_engine_object(0, parent).unwrap();
    let ce = *core.get_player_engine_object(0, child).unwrap();
    assert_eq!(core.backend().live_attachments[&pe], "vehicle:42");
    assert_eq!(
        core.backend().live_attachments[&ce],
        format!("object:{}", pe.1)
    );

    // Detaching parent keeps parent valid and removes its attachment on next tick.
    assert!(core.detach_object(parent));
    assert!(matches!(
        core.get_object_attachment(child),
        Some(AttachmentTarget::DynamicObject { .. })
    ));
}

#[test]
fn area_aabb_grid_and_all_shapes() {
    let mut grid = SpatialAabbGrid2D::new(100.0, 4);
    grid.insert(1_u32, -50.0, -50.0, 150.0, 150.0);
    grid.insert(2_u32, 0.0, 0.0, 2000.0, 2000.0); // oversized -> global

    let mut out = Vec::new();
    grid.query_point(120.0, 120.0, &mut out);
    assert_eq!(out.len(), 2);
    assert!(out.contains(&1));
    assert!(out.contains(&2));

    let circle = AreaShape::circle(Vector2::new(10.0, 10.0), 5.0);
    assert!(circle.contains(Vector3::new(13.0, 14.0, 999.0)));
    assert!(!circle.contains(Vector3::new(16.0, 10.0, 0.0)));

    let cylinder = AreaShape::cylinder(Vector2::new(0.0, 0.0), 10.0, 20.0, 5.0);
    assert!(cylinder.contains(Vector3::new(3.0, 4.0, 15.0)));
    assert!(!cylinder.contains(Vector3::new(0.0, 0.0, 25.0)));

    let sphere = AreaShape::sphere(Vector3::new(0.0, 0.0, 10.0), 5.0);
    assert!(sphere.contains(Vector3::new(0.0, 3.0, 14.0)));
    assert!(!sphere.contains(Vector3::new(0.0, 0.0, 16.0)));

    let rect = AreaShape::rectangle(Vector2::new(10.0, 10.0), Vector2::new(-10.0, -10.0));
    assert!(rect.contains(Vector3::new(0.0, 0.0, 50.0)));
    assert!(!rect.contains(Vector3::new(11.0, 0.0, 0.0)));

    let cuboid = AreaShape::cuboid(Vector3::new(5.0, 5.0, 5.0), Vector3::new(0.0, 0.0, 0.0));
    assert!(cuboid.contains(Vector3::new(2.5, 2.5, 2.5)));
    assert!(!cuboid.contains(Vector3::new(2.5, 2.5, 6.0)));

    // L-shaped polygon
    let poly = AreaShape::polygon_3d(
        vec![
            Vector2::new(0.0, 0.0),
            Vector2::new(10.0, 0.0),
            Vector2::new(10.0, 5.0),
            Vector2::new(5.0, 5.0),
            Vector2::new(5.0, 10.0),
            Vector2::new(0.0, 10.0),
        ],
        0.0,
        10.0,
    );
    assert!(poly.contains(Vector3::new(2.0, 8.0, 5.0)));
    assert!(!poly.contains(Vector3::new(8.0, 8.0, 5.0)));
    assert!(!poly.contains(Vector3::new(2.0, 8.0, 12.0)));
}

#[test]
fn area_enter_leave_filters_and_vehicle_attachment() {
    let mut backend = MockBackend::default();
    backend.set_player(0, Vector3::new(0.0, 0.0, 0.0), 0, 0);
    backend.vehicles.insert(9, Vector3::new(100.0, 0.0, 0.0));

    let config = StreamerConfig {
        update_interval: Duration::from_millis(50),
        ..Default::default()
    };
    let mut core = StreamerCore::new(config, backend);
    let t0 = Instant::now();
    core.on_player_connect(0, 0);

    let zone_low = core.create_area(
        DynamicAreaSpec::new(AreaShape::circle(Vector2::new(0.0, 0.0), 10.0)).priority(1),
    );
    let zone_high = core.create_area(
        DynamicAreaSpec::new(AreaShape::sphere(Vector3::new(0.0, 0.0, 0.0), 10.0))
            .worlds(0)
            .priority(10),
    );
    let car_aura = core.create_area(DynamicAreaSpec::new(AreaShape::circle(
        Vector2::new(0.0, 0.0),
        5.0,
    )));
    assert!(core.attach_area_to_vehicle(car_aura, 9, Vector3::default()));

    // First tick: enters high-priority zone before low-priority zone.
    let ev1 = core.tick_at(t0);
    assert_eq!(
        ev1.area_transitions,
        vec![
            AreaTransition::Enter {
                player: 0,
                area: zone_high
            },
            AreaTransition::Enter {
                player: 0,
                area: zone_low
            },
        ]
    );
    assert!(core.is_player_in_area(0, zone_high));
    assert!(!core.is_player_in_area(0, car_aura));

    // Drive vehicle 9 onto player 0 -> player enters car_aura without moving!
    core.backend_mut_for_test()
        .vehicles
        .insert(9, Vector3::new(2.0, 0.0, 0.0));
    let ev2 = core.tick_at(t0 + Duration::from_millis(60));
    assert_eq!(
        ev2.area_transitions,
        vec![AreaTransition::Enter {
            player: 0,
            area: car_aura
        }]
    );

    // Move player to world 2 -> leaves zone_high (world=0), stays in zone_low & car_aura (world=All).
    core.backend_mut_for_test()
        .set_player(0, Vector3::new(0.0, 0.0, 0.0), 2, 0);
    let ev3 = core.tick_at(t0 + Duration::from_millis(120));
    assert_eq!(
        ev3.area_transitions,
        vec![AreaTransition::Leave {
            player: 0,
            area: zone_high
        }]
    );
}

#[test]
fn text_labels_live_update_and_player_attachment() {
    let mut backend = MockBackend::default();
    backend.set_player(0, Vector3::new(0.0, 0.0, 0.0), 0, 0);
    backend.set_player(1, Vector3::new(500.0, 0.0, 0.0), 0, 0);

    let config = StreamerConfig {
        update_interval: Duration::from_millis(50),
        ..Default::default()
    };
    let mut core = StreamerCore::new(config, backend);
    let t0 = Instant::now();
    core.on_player_connect(0, 0);
    core.on_player_connect(1, 1);

    let lbl = core.create_text_label(
        DynamicTextLabelSpec::new(
            "VIP",
            Colour::from_rgba(0xFFFFFFFF),
            Vector3::new(0.0, 0.0, 0.5),
            20.0,
        )
        .stream_distance(50.0)
        .attached_to_player(1),
    );

    // Player 1 is at x=500, out of Player 0's range.
    core.tick_at(t0);
    assert!(!core.is_text_label_streamed_for(0, lbl));
    assert!(core.is_text_label_streamed_for(1, lbl));

    // Player 1 moves close to Player 0 -> label streams in for Player 0 too!
    core.backend_mut_for_test()
        .set_player(1, Vector3::new(10.0, 0.0, 0.0), 0, 0);
    core.tick_at(t0 + Duration::from_millis(60));
    assert!(core.is_text_label_streamed_for(0, lbl));

    // Live text update pushes to both active labels.
    assert!(core.update_text_label_text(lbl, Colour::from_rgba(0xFF0000FF), "MOD"));
    assert_eq!(core.backend().live_labels.len(), 2);
    assert!(core
        .backend()
        .live_labels
        .values()
        .all(|(c, t)| *c == Colour::from_rgba(0xFF0000FF) && t == "MOD"));
}

#[test]
fn map_icons_reuse_slots_and_respect_cap() {
    let mut backend = MockBackend::default();
    backend.set_player(0, Vector3::new(0.0, 0.0, 0.0), 0, 0);

    let config = StreamerConfig {
        max_map_icons_per_player: 2,
        update_interval: Duration::from_millis(50),
        ..Default::default()
    };
    let mut core = StreamerCore::new(config, backend);
    let t0 = Instant::now();
    core.on_player_connect(0, 0);

    let i1 = core.create_map_icon(
        DynamicMapIconSpec::new(
            Vector3::new(10.0, 0.0, 0.0),
            19,
            Colour::from_rgba(0xFFFFFFFF),
        )
        .stream_distance(100.0)
        .priority(1),
    );
    let i2 = core.create_map_icon(
        DynamicMapIconSpec::new(
            Vector3::new(20.0, 0.0, 0.0),
            20,
            Colour::from_rgba(0xFFFFFFFF),
        )
        .stream_distance(100.0)
        .priority(5),
    );
    let i3 = core.create_map_icon(
        DynamicMapIconSpec::new(
            Vector3::new(30.0, 0.0, 0.0),
            21,
            Colour::from_rgba(0xFFFFFFFF),
        )
        .stream_distance(100.0)
        .priority(2),
    );

    core.tick_at(t0);
    assert_eq!(core.streamed_map_icon_count_for(0), 2);
    assert!(core.is_map_icon_streamed_for(0, i2));
    assert!(core.is_map_icon_streamed_for(0, i3));
    assert!(!core.is_map_icon_streamed_for(0, i1));

    // Boost i1 priority above i3 -> i3's slot is freed and reused for i1.
    core.set_map_icon_priority(i1, 10);
    core.tick_at(t0 + Duration::from_millis(60));
    assert!(core.is_map_icon_streamed_for(0, i1));
    assert!(core.is_map_icon_streamed_for(0, i2));
    assert!(!core.is_map_icon_streamed_for(0, i3));
    assert_eq!(core.backend().live_map_icons.len(), 2);
}

#[test]
fn checkpoints_and_race_checkpoints_switch_nearest_or_highest_priority() {
    let mut backend = MockBackend::default();
    backend.set_player(0, Vector3::new(0.0, 0.0, 0.0), 0, 0);

    let config = StreamerConfig {
        update_interval: Duration::from_millis(50),
        ..Default::default()
    };
    let mut core = StreamerCore::new(config, backend);
    let t0 = Instant::now();
    core.on_player_connect(0, 0);

    let cp_far = core.create_checkpoint(
        DynamicCheckpointSpec::new(Vector3::new(50.0, 0.0, 0.0), 3.0).stream_distance(100.0),
    );
    let cp_near = core.create_checkpoint(
        DynamicCheckpointSpec::new(Vector3::new(10.0, 0.0, 0.0), 3.0).stream_distance(100.0),
    );
    let rcp = core.create_race_checkpoint(
        DynamicRaceCheckpointSpec::new(
            RaceCheckpointType::Normal,
            Vector3::new(20.0, 0.0, 0.0),
            Vector3::new(40.0, 0.0, 0.0),
            4.0,
        )
        .stream_distance(100.0),
    );

    core.tick_at(t0);
    assert_eq!(core.visible_checkpoint_for(0), Some(cp_near));
    assert_eq!(core.visible_race_checkpoint_for(0), Some(rcp));

    assert_eq!(core.on_player_checkpoint_state(0, true), Some(cp_near));
    assert!(core.is_player_in_checkpoint(0, cp_near));

    // Destroy cp_near -> automatically switches visible checkpoint to cp_far and clears in_checkpoint.
    assert!(core.destroy_checkpoint(cp_near));
    core.tick_at(t0 + Duration::from_millis(60));
    assert_eq!(core.visible_checkpoint_for(0), Some(cp_far));
    assert!(!core.is_player_in_checkpoint(0, cp_far));
    assert_eq!(
        core.backend().live_checkpoints[&0],
        Vector3::new(50.0, 0.0, 0.0)
    );
}

#[test]
fn global_pickups_and_actors_pool_priority_and_visibility() {
    let mut backend = MockBackend::default();
    backend.set_player(0, Vector3::new(0.0, 0.0, 0.0), 0, 0);
    backend.set_player(1, Vector3::new(500.0, 0.0, 0.0), 0, 1); // interior 1

    let config = StreamerConfig {
        max_pickups: 1,
        max_actors: 1,
        update_interval: Duration::from_millis(50),
        ..Default::default()
    };
    let mut core = StreamerCore::new(config, backend);
    let t0 = Instant::now();
    core.on_player_connect(0, 0);
    core.on_player_connect(1, 1);

    let p_low = core.create_pickup(
        DynamicPickupSpec::new(1239, 1, Vector3::new(10.0, 0.0, 0.0))
            .stream_distance(100.0)
            .priority(1),
    );
    let p_high = core.create_pickup(
        DynamicPickupSpec::new(1240, 1, Vector3::new(490.0, 0.0, 0.0))
            .stream_distance(100.0)
            .interiors(1)
            .priority(10),
    );

    let actor = core.create_actor(
        DynamicActorSpec::new(71, Vector3::new(10.0, 0.0, 0.0), 90.0).stream_distance(100.0),
    );

    core.tick_at(t0);
    // Global cap is 1 -> p_high wins over p_low, and is hidden for player 0 (interior 0 != 1).
    assert_eq!(core.streamed_pickup_count(), 1);
    assert!(core.is_pickup_streamed(p_high));
    assert!(!core.is_pickup_streamed(p_low));
    let (&engine_pid, (_, vis_map)) = core.backend().live_pickups.iter().next().unwrap();
    assert_eq!(vis_map.get(&0), Some(&false));
    assert_eq!(
        core.resolve_engine_pickup(engine_pid as usize),
        Some(p_high)
    );

    assert!(core.is_actor_streamed(actor));
    let anim = AnimationData::new(4.1, true, false, false, false, 0, "DANCING", "DAN_LOOP_A");
    assert!(core.set_actor_animation(actor, Some(anim)));
    core.tick_at(t0 + Duration::from_millis(60));
    let (_, live_anim) = core.backend().live_actors.values().next().unwrap();
    assert!(live_anim.is_some());

    // Destroy p_high -> p_low immediately streams into the freed global pickup slot.
    assert!(core.destroy_pickup(p_high));
    core.tick_at(t0 + Duration::from_millis(120));
    assert!(core.is_pickup_streamed(p_low));
}

#[test]
fn extra_data_attaches_cleans_up_on_destroy_and_rejects_stale() {
    let mut core = StreamerCore::new(StreamerConfig::default(), MockBackend::default());

    let obj = core.create_object(DynamicObjectSpec::new(
        1337,
        Vector3::new(0.0, 0.0, 0.0),
        Vector3::default(),
    ));
    let area = core.create_area(DynamicAreaSpec::new(AreaShape::circle(
        Vector2::new(0.0, 0.0),
        10.0,
    )));

    assert!(core.set_extra(obj, "gate_west".to_string()));
    assert!(core.set_extra(area, 99_i32));
    assert_eq!(
        core.get_extra::<_, String>(obj).map(String::as_str),
        Some("gate_west")
    );
    assert_eq!(core.get_extra::<_, i32>(area), Some(&99));
    // Wrong type returns None without dropping the stored value.
    assert_eq!(core.take_extra::<_, i32>(obj), None);
    assert_eq!(
        core.get_extra::<_, String>(obj).map(String::as_str),
        Some("gate_west")
    );

    // Destroying item automatically cleans up attached extra data.
    assert!(core.destroy_object(obj));
    assert_eq!(core.get_extra::<_, String>(obj), None);
    assert!(!core.set_extra(obj, "stale".to_string()));
}

#[test]
fn round_robin_budget_caps_per_tick_updates_fairly() {
    let mut backend = MockBackend::default();
    for pid in 0..4 {
        backend.set_player(pid, Vector3::new(0.0, 0.0, 0.0), 0, 0);
    }

    let config = StreamerConfig {
        max_players_per_tick: Some(2),
        update_interval: Duration::from_millis(50),
        ..Default::default()
    };
    let mut core = StreamerCore::new(config, backend);
    let t0 = Instant::now();
    for pid in 0..4 {
        core.on_player_connect(pid, pid);
    }

    let obj = core.create_object(
        DynamicObjectSpec::new(1337, Vector3::new(5.0, 0.0, 0.0), Vector3::default())
            .stream_distance(100.0),
    );

    // Tick 1 updates first 2 players; Tick 2 (1ms later) updates the remaining 2 players!
    core.tick_at(t0);
    let first_wave: usize = (0..4)
        .filter(|&pid| core.is_object_streamed_for(pid, obj))
        .count();
    assert_eq!(first_wave, 2);

    core.tick_at(t0 + Duration::from_millis(1));
    let second_wave: usize = (0..4)
        .filter(|&pid| core.is_object_streamed_for(pid, obj))
        .count();
    assert_eq!(second_wave, 4);
}

#[test]
fn update_player_at_pos_prestreams_at_override_location() {
    let mut backend = MockBackend::default();
    backend.set_player(0, Vector3::new(0.0, 0.0, 0.0), 0, 0);

    let mut core = StreamerCore::new(StreamerConfig::default(), backend);
    let t0 = Instant::now();
    core.on_player_connect(0, 0);

    let obj_origin = core.create_object(
        DynamicObjectSpec::new(1337, Vector3::new(5.0, 0.0, 0.0), Vector3::default())
            .worlds(0)
            .interiors(0)
            .stream_distance(100.0),
    );
    let obj_dest = core.create_object(
        DynamicObjectSpec::new(1338, Vector3::new(2005.0, 2000.0, 10.0), Vector3::default())
            .worlds(7)
            .interiors(3)
            .stream_distance(100.0),
    );
    let area_dest = core.create_area(
        DynamicAreaSpec::new(AreaShape::circle(Vector2::new(2000.0, 2000.0), 5.0))
            .worlds(7)
            .interiors(3),
    );
    let pickup_dest = core.create_pickup(
        DynamicPickupSpec::new(1240, 1, Vector3::new(2002.0, 2000.0, 10.0))
            .worlds(7)
            .interiors(3)
            .stream_distance(100.0),
    );

    core.tick_at(t0);
    assert!(core.is_object_streamed_for(0, obj_origin));
    assert!(!core.is_object_streamed_for(0, obj_dest));
    assert!(!core.is_player_in_area(0, area_dest));
    assert!(!core.is_pickup_streamed(pickup_dest));

    // Pre-stream at destination before backend's deferred PlayerContext reflects the move.
    core.update_player_at_pos(
        0,
        0,
        Vector3::new(2000.0, 2000.0, 10.0),
        Some(7),
        Some(3),
        t0 + Duration::from_millis(10),
    );
    assert!(!core.is_object_streamed_for(0, obj_origin));
    assert!(core.is_object_streamed_for(0, obj_dest));
    assert!(core.is_player_in_area(0, area_dest));
    assert!(core.is_pickup_streamed(pickup_dest));
    let (_, vis_map) = core.backend().live_pickups.values().next().unwrap();
    assert_ne!(vis_map.get(&0), Some(&false));
}

#[test]
fn per_player_toggle_item_and_toggle_all_items_filter_all_types() {
    let mut backend = MockBackend::default();
    backend.set_player(0, Vector3::new(0.0, 0.0, 0.0), 0, 0);
    // Player 1 is outside the radius-10 area but within stream distance of object/pickup.
    backend.set_player(1, Vector3::new(20.0, 0.0, 0.0), 0, 0);

    let mut core = StreamerCore::new(StreamerConfig::default(), backend);
    let t0 = Instant::now();
    core.on_player_connect(0, 0);
    core.on_player_connect(1, 1);

    let obj = core.create_object(
        DynamicObjectSpec::new(1337, Vector3::new(5.0, 0.0, 0.0), Vector3::default())
            .stream_distance(100.0),
    );
    let obj2 = core.create_object(
        DynamicObjectSpec::new(1338, Vector3::new(6.0, 0.0, 0.0), Vector3::default())
            .stream_distance(100.0),
    );
    let area = core.create_area(DynamicAreaSpec::new(AreaShape::circle(
        Vector2::new(0.0, 0.0),
        10.0,
    )));
    let pickup = core.create_pickup(
        DynamicPickupSpec::new(1240, 1, Vector3::new(2.0, 0.0, 0.0)).stream_distance(100.0),
    );

    let ev0 = core.tick_at(t0);
    assert!(core.is_object_streamed_for(0, obj));
    assert!(core.is_object_streamed_for(0, obj2));
    assert!(core.is_object_streamed_for(1, obj));
    assert!(core.is_player_in_area(0, area));
    assert_eq!(
        ev0.area_transitions,
        vec![AreaTransition::Enter { player: 0, area }]
    );
    assert!(core.is_pickup_streamed(pickup));
    assert_ne!(
        core.backend()
            .live_pickups
            .values()
            .next()
            .unwrap()
            .1
            .get(&0),
        Some(&false)
    );

    // Individual item toggles hide object, leave area, and hide pickup for player 0 only.
    assert!(core.toggle_item(0, obj, false));
    assert_eq!(core.is_item_toggled(0, obj), Some(false));
    assert!(core.toggle_item(0, area, false));
    assert!(core.toggle_item(0, pickup, false));

    let ev1 = core.tick_at(t0 + Duration::from_millis(60));
    assert!(!core.is_object_streamed_for(0, obj));
    assert!(core.is_object_streamed_for(1, obj));
    assert!(core.is_object_streamed_for(0, obj2));
    assert!(!core.is_player_in_area(0, area));
    assert_eq!(
        ev1.area_transitions,
        vec![AreaTransition::Leave { player: 0, area }]
    );
    assert_eq!(
        core.backend()
            .live_pickups
            .values()
            .next()
            .unwrap()
            .1
            .get(&0),
        Some(&false)
    );

    // Re-enabling pickup transitions visibility explicitly back to true.
    assert!(core.toggle_item(0, pickup, true));
    core.tick_at(t0 + Duration::from_millis(120));
    assert_eq!(
        core.backend()
            .live_pickups
            .values()
            .next()
            .unwrap()
            .1
            .get(&0),
        Some(&true)
    );

    // Category disable hides all objects, then a single-item exception re-enables only `obj`.
    assert!(core.toggle_all_items(0, ItemType::Object, false));
    assert_eq!(core.is_all_items_toggled(0, ItemType::Object), Some(false));
    assert_eq!(core.is_item_toggled(0, obj), Some(false));
    core.tick_at(t0 + Duration::from_millis(180));
    assert!(!core.is_object_streamed_for(0, obj));
    assert!(!core.is_object_streamed_for(0, obj2));
    assert!(core.is_object_streamed_for(1, obj));

    assert!(core.toggle_item(0, obj, true));
    assert_eq!(core.is_all_items_toggled(0, ItemType::Object), Some(false));
    assert_eq!(core.is_item_toggled(0, obj), Some(true));
    assert_eq!(core.is_item_toggled(0, obj2), Some(false));
    core.tick_at(t0 + Duration::from_millis(240));
    assert!(core.is_object_streamed_for(0, obj));
    assert!(!core.is_object_streamed_for(0, obj2));
}
