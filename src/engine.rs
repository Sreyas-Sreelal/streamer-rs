use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use omp::types::animationdata::AnimationData;
use omp::types::colour::Colour;
use omp::types::vector::Vector3;

use crate::arena::{Arena, Handle};
use crate::dynamic_area::{AreaShape, AreaTag, DynamicArea, DynamicAreaId, DynamicAreaSpec};
use crate::extra::{ExtraStore, ItemType, StreamerItemId};
use crate::filter::Filter;
use crate::items::{
    ActorTag, CheckpointTag, DynamicActor, DynamicActorId, DynamicActorSpec, DynamicCheckpoint,
    DynamicCheckpointId, DynamicCheckpointSpec, DynamicMapIcon, DynamicMapIconId,
    DynamicMapIconSpec, DynamicPickup, DynamicPickupId, DynamicPickupSpec, DynamicRaceCheckpoint,
    DynamicRaceCheckpointId, DynamicRaceCheckpointSpec, DynamicTextLabel, DynamicTextLabelId,
    DynamicTextLabelSpec, MapIconTag, PickupTag, RaceCheckpointTag, TextLabelAttachment,
    TextLabelTag, MAX_PLAYER_MAP_ICON_SLOTS,
};
use crate::object::{
    AttachmentTarget, DynamicObject, DynamicObjectId, DynamicObjectSpec, MoveState, ObjectMaterial,
    ObjectTag, MAX_MATERIAL_SLOTS, NO_ROT_CHANGE,
};
use crate::spatial::{SpatialAabbGrid2D, SpatialGrid2D};

/// Runtime tuning parameters for the streamer.
#[derive(Clone, Debug)]
pub struct StreamerConfig {
    /// Grid cell width/height in GTA world units.
    pub cell_size: f32,
    /// Items with `stream_distance` above this threshold are placed in a global fallback bucket.
    pub large_radius_threshold: f32,
    /// Maximum number of dynamic objects streamed simultaneously per player.
    pub max_objects_per_player: usize,
    /// Maximum number of 3D text labels streamed simultaneously per player.
    pub max_text_labels_per_player: usize,
    /// Maximum number of map icons streamed simultaneously per player (up to 100).
    pub max_map_icons_per_player: usize,
    /// Maximum number of pickups active simultaneously in the global server pool.
    pub max_pickups: usize,
    /// Maximum number of actors active simultaneously in the global server pool.
    pub max_actors: usize,
    /// Optional cap on how many due players are updated per server tick (round-robin).
    ///
    /// `None` updates every due player each tick; `Some(n)` bounds worst-case tick latency on
    /// high-population servers.
    pub max_players_per_tick: Option<usize>,
    /// Minimum interval between automatic streaming updates per player.
    pub update_interval: Duration,
}

impl Default for StreamerConfig {
    fn default() -> Self {
        Self {
            cell_size: 200.0,
            large_radius_threshold: 400.0,
            max_objects_per_player: 500,
            max_text_labels_per_player: 1024,
            max_map_icons_per_player: MAX_PLAYER_MAP_ICON_SLOTS,
            max_pickups: 4096,
            max_actors: 900,
            max_players_per_tick: None,
            update_interval: Duration::from_millis(50),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PlayerContext {
    pub id: i32,
    pub pos: Vector3,
    pub world: i32,
    pub interior: i32,
}

/// Abstraction over open.mp player/object calls so the streaming engine can be unit-tested offline.
pub(crate) trait StreamBackend {
    type PlayerHandle: Copy;
    type ObjectHandle;
    type TextLabelHandle;
    type PickupHandle;
    type ActorHandle;

    fn player_context(&self, player: Self::PlayerHandle) -> PlayerContext;

    fn vehicle_pos(&self, vehicle_id: i32) -> Option<Vector3>;

    fn player_pos(&self, player_id: i32) -> Option<Vector3>;

    fn create_player_object(
        &mut self,
        player: Self::PlayerHandle,
        spec: &DynamicObjectSpec,
    ) -> Option<(Self::ObjectHandle, usize)>;

    fn destroy_player_object(
        &mut self,
        player: Self::PlayerHandle,
        obj: Self::ObjectHandle,
    ) -> bool;

    fn update_player_object_transform(
        &mut self,
        obj: &Self::ObjectHandle,
        pos: Vector3,
        rot: Vector3,
    );

    fn set_player_object_no_camera_collision(&mut self, obj: &Self::ObjectHandle);

    fn move_player_object(
        &mut self,
        obj: &Self::ObjectHandle,
        target_pos: Vector3,
        speed: f32,
        target_rot: Vector3,
    );

    fn stop_player_object(&mut self, obj: &Self::ObjectHandle);

    fn set_player_object_material(
        &mut self,
        obj: &Self::ObjectHandle,
        index: i32,
        material: &ObjectMaterial,
    );

    fn attach_player_object_to_vehicle(
        &mut self,
        obj: &Self::ObjectHandle,
        vehicle_id: i32,
        offset: Vector3,
        rot: Vector3,
    ) -> bool;

    fn attach_player_object_to_player(
        &mut self,
        obj: &Self::ObjectHandle,
        player_id: i32,
        offset: Vector3,
        rot: Vector3,
    ) -> bool;

    fn attach_player_object_to_object(
        &mut self,
        obj: &Self::ObjectHandle,
        parent: &Self::ObjectHandle,
        offset: Vector3,
        rot: Vector3,
    ) -> bool;

    fn create_player_text_label(
        &mut self,
        player: Self::PlayerHandle,
        spec: &DynamicTextLabelSpec,
    ) -> Option<Self::TextLabelHandle>;

    fn destroy_player_text_label(
        &mut self,
        player: Self::PlayerHandle,
        label: Self::TextLabelHandle,
    ) -> bool;

    fn update_player_text_label(
        &mut self,
        label: &Self::TextLabelHandle,
        colour: Colour,
        text: &str,
    );

    fn set_player_map_icon(
        &mut self,
        player: Self::PlayerHandle,
        slot: i32,
        spec: &DynamicMapIconSpec,
    ) -> bool;

    fn remove_player_map_icon(&mut self, player: Self::PlayerHandle, slot: i32) -> bool;

    fn set_player_checkpoint(
        &mut self,
        player: Self::PlayerHandle,
        spec: &DynamicCheckpointSpec,
    ) -> bool;

    fn disable_player_checkpoint(&mut self, player: Self::PlayerHandle) -> bool;

    fn set_player_race_checkpoint(
        &mut self,
        player: Self::PlayerHandle,
        spec: &DynamicRaceCheckpointSpec,
    ) -> bool;

    fn disable_player_race_checkpoint(&mut self, player: Self::PlayerHandle) -> bool;

    fn create_pickup(&mut self, spec: &DynamicPickupSpec) -> Option<(Self::PickupHandle, usize)>;

    fn destroy_pickup(&mut self, pickup: Self::PickupHandle) -> bool;

    fn set_pickup_visible_for_player(
        &mut self,
        pickup: &Self::PickupHandle,
        player: Self::PlayerHandle,
        visible: bool,
    );

    fn create_actor(&mut self, spec: &DynamicActorSpec) -> Option<(Self::ActorHandle, usize)>;

    fn destroy_actor(&mut self, actor: Self::ActorHandle) -> bool;

    fn apply_actor_animation(
        &mut self,
        actor: &Self::ActorHandle,
        animation: Option<&AnimationData>,
    );
}

struct ActivePickup<P> {
    handle: P,
    engine_key: usize,
    recreate_rev: u64,
    hidden_for: HashSet<i32>,
}

struct ActiveActor<A> {
    handle: A,
    engine_key: usize,
    recreate_rev: u64,
    anim_rev: u64,
}

struct ActiveObject<O> {
    engine_obj: O,
    engine_key: usize,
    transform_rev: u64,
    recreate_rev: u64,
}

struct ActiveTextLabel<L> {
    engine_label: L,
    text_rev: u64,
    recreate_rev: u64,
}

#[derive(Clone, Copy, Debug)]
struct ActiveMapIcon {
    slot: i32,
    rev: u64,
}

struct PlayerStreamState<P: Copy, O, L> {
    handle: P,
    active_objects: HashMap<DynamicObjectId, ActiveObject<O>>,
    engine_to_object: HashMap<usize, DynamicObjectId>,
    active_text_labels: HashMap<DynamicTextLabelId, ActiveTextLabel<L>>,
    active_map_icons: HashMap<DynamicMapIconId, ActiveMapIcon>,
    free_map_icon_slots: Vec<i32>,
    active_checkpoint: Option<(DynamicCheckpointId, u64)>,
    in_checkpoint: bool,
    active_race_checkpoint: Option<(DynamicRaceCheckpointId, u64)>,
    in_race_checkpoint: bool,
    active_areas: HashSet<DynamicAreaId>,
    disabled_kinds: u8,
    disabled_items: HashSet<(u8, u64)>,
    enabled_overrides: HashSet<(u8, u64)>,
    last_update: Option<Instant>,
}

impl<P: Copy, O, L> PlayerStreamState<P, O, L> {
    fn new(handle: P, max_map_icons: usize) -> Self {
        let cap = max_map_icons.min(MAX_PLAYER_MAP_ICON_SLOTS) as i32;
        Self {
            handle,
            active_objects: HashMap::new(),
            engine_to_object: HashMap::new(),
            active_text_labels: HashMap::new(),
            active_map_icons: HashMap::new(),
            free_map_icon_slots: (0..cap).rev().collect(),
            active_checkpoint: None,
            in_checkpoint: false,
            active_race_checkpoint: None,
            in_race_checkpoint: false,
            active_areas: HashSet::new(),
            disabled_kinds: 0,
            disabled_items: HashSet::new(),
            enabled_overrides: HashSet::new(),
            last_update: None,
        }
    }

    #[inline]
    fn is_kind_enabled(&self, kind: u8) -> bool {
        (self.disabled_kinds & (1 << kind)) == 0
    }

    #[inline]
    fn is_item_enabled(&self, kind: u8, raw: u64) -> bool {
        if self.is_kind_enabled(kind) {
            self.disabled_items.is_empty() || !self.disabled_items.contains(&(kind, raw))
        } else {
            self.enabled_overrides.contains(&(kind, raw))
        }
    }

    #[inline]
    fn has_toggles_for(&self, kind: u8) -> bool {
        !self.is_kind_enabled(kind) || self.disabled_items.iter().any(|&(k, _)| k == kind)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AreaTransition<P: Copy> {
    Leave { player: P, area: DynamicAreaId },
    Enter { player: P, area: DynamicAreaId },
}

#[derive(Debug)]
pub(crate) struct TickEvents<P: Copy> {
    pub moved_objects: Vec<DynamicObjectId>,
    pub area_transitions: Vec<AreaTransition<P>>,
}

#[derive(Clone, Copy)]
struct RankedCandidate<K: Copy> {
    id: K,
    priority: i32,
    dist_sq: f32,
}

type PlayerStateMap<B> = HashMap<
    i32,
    PlayerStreamState<
        <B as StreamBackend>::PlayerHandle,
        <B as StreamBackend>::ObjectHandle,
        <B as StreamBackend>::TextLabelHandle,
    >,
>;

pub(crate) struct StreamerCore<B: StreamBackend> {
    config: StreamerConfig,
    backend: B,
    objects: Arena<ObjectTag, DynamicObject>,
    object_grid: SpatialGrid2D<DynamicObjectId>,
    areas: Arena<AreaTag, DynamicArea>,
    area_grid: SpatialAabbGrid2D<DynamicAreaId>,
    text_labels: Arena<TextLabelTag, DynamicTextLabel>,
    text_label_grid: SpatialGrid2D<DynamicTextLabelId>,
    attached_text_labels: HashSet<DynamicTextLabelId>,
    map_icons: Arena<MapIconTag, DynamicMapIcon>,
    map_icon_grid: SpatialGrid2D<DynamicMapIconId>,
    checkpoints: Arena<CheckpointTag, DynamicCheckpoint>,
    checkpoint_grid: SpatialGrid2D<DynamicCheckpointId>,
    race_checkpoints: Arena<RaceCheckpointTag, DynamicRaceCheckpoint>,
    race_checkpoint_grid: SpatialGrid2D<DynamicRaceCheckpointId>,
    pickups: Arena<PickupTag, DynamicPickup>,
    pickup_grid: SpatialGrid2D<DynamicPickupId>,
    active_pickups: HashMap<DynamicPickupId, ActivePickup<B::PickupHandle>>,
    engine_to_pickup: HashMap<usize, DynamicPickupId>,
    actors: Arena<ActorTag, DynamicActor>,
    actor_grid: SpatialGrid2D<DynamicActorId>,
    active_actors: HashMap<DynamicActorId, ActiveActor<B::ActorHandle>>,
    engine_to_actor: HashMap<usize, DynamicActorId>,
    last_global_update: Option<Instant>,
    moving_objects: HashSet<DynamicObjectId>,
    attached_objects: HashSet<DynamicObjectId>,
    attached_areas: HashSet<DynamicAreaId>,
    players: PlayerStateMap<B>,
    player_order: Vec<i32>,
    player_cursor: usize,
    extra_store: ExtraStore,
    pending_area_events: Vec<AreaTransition<B::PlayerHandle>>,
    scratch_candidates: Vec<DynamicObjectId>,
    scratch_ranked: Vec<RankedCandidate<DynamicObjectId>>,
    scratch_desired: HashSet<DynamicObjectId>,
    scratch_to_destroy: Vec<DynamicObjectId>,
    scratch_player_ids: Vec<i32>,
    scratch_moving: Vec<DynamicObjectId>,
    scratch_attached: Vec<DynamicObjectId>,
    scratch_deferred_attach: Vec<DynamicObjectId>,
    scratch_area_candidates: Vec<DynamicAreaId>,
    scratch_current_areas: HashSet<DynamicAreaId>,
    scratch_area_ids: Vec<DynamicAreaId>,
    scratch_label_ids: Vec<DynamicTextLabelId>,
}

impl<B: StreamBackend> StreamerCore<B> {
    pub fn new(config: StreamerConfig, backend: B) -> Self {
        let object_grid = SpatialGrid2D::new(config.cell_size, config.large_radius_threshold);
        let area_grid = SpatialAabbGrid2D::new(config.cell_size, 8);
        let text_label_grid = SpatialGrid2D::new(config.cell_size, config.large_radius_threshold);
        let map_icon_grid = SpatialGrid2D::new(config.cell_size, config.large_radius_threshold);
        let checkpoint_grid = SpatialGrid2D::new(config.cell_size, config.large_radius_threshold);
        let race_checkpoint_grid =
            SpatialGrid2D::new(config.cell_size, config.large_radius_threshold);
        let pickup_grid = SpatialGrid2D::new(config.cell_size, config.large_radius_threshold);
        let actor_grid = SpatialGrid2D::new(config.cell_size, config.large_radius_threshold);
        Self {
            config,
            backend,
            objects: Arena::new(),
            object_grid,
            areas: Arena::new(),
            area_grid,
            text_labels: Arena::new(),
            text_label_grid,
            attached_text_labels: HashSet::new(),
            map_icons: Arena::new(),
            map_icon_grid,
            checkpoints: Arena::new(),
            checkpoint_grid,
            race_checkpoints: Arena::new(),
            race_checkpoint_grid,
            pickups: Arena::new(),
            pickup_grid,
            active_pickups: HashMap::new(),
            engine_to_pickup: HashMap::new(),
            actors: Arena::new(),
            actor_grid,
            active_actors: HashMap::new(),
            engine_to_actor: HashMap::new(),
            last_global_update: None,
            moving_objects: HashSet::new(),
            attached_objects: HashSet::new(),
            attached_areas: HashSet::new(),
            players: HashMap::new(),
            player_order: Vec::new(),
            player_cursor: 0,
            extra_store: ExtraStore::default(),
            pending_area_events: Vec::new(),
            scratch_candidates: Vec::new(),
            scratch_ranked: Vec::new(),
            scratch_desired: HashSet::new(),
            scratch_to_destroy: Vec::new(),
            scratch_player_ids: Vec::new(),
            scratch_moving: Vec::new(),
            scratch_attached: Vec::new(),
            scratch_deferred_attach: Vec::new(),
            scratch_area_candidates: Vec::new(),
            scratch_current_areas: HashSet::new(),
            scratch_area_ids: Vec::new(),
            scratch_label_ids: Vec::new(),
        }
    }

    #[cfg(test)]
    pub fn backend(&self) -> &B {
        &self.backend
    }

    #[cfg(test)]
    pub fn backend_mut_for_test(&mut self) -> &mut B {
        &mut self.backend
    }

    pub fn on_player_connect(&mut self, player_id: i32, handle: B::PlayerHandle) {
        let max_icons = self.config.max_map_icons_per_player;
        self.players.entry(player_id).or_insert_with(|| {
            self.player_order.push(player_id);
            PlayerStreamState::new(handle, max_icons)
        });
    }

    pub fn on_player_disconnect(&mut self, player_id: i32) {
        if self.players.remove(&player_id).is_some() {
            if let Some(pos) = self.player_order.iter().position(|&id| id == player_id) {
                self.player_order.swap_remove(pos);
            }
            if !self.player_order.is_empty() {
                self.player_cursor %= self.player_order.len();
            } else {
                self.player_cursor = 0;
            }
        }
        for active in self.active_pickups.values_mut() {
            active.hidden_for.remove(&player_id);
        }
    }

    pub fn is_valid_item_raw(&self, kind: u8, raw: u64) -> bool {
        match kind {
            x if x == ItemType::Object as u8 => self.objects.contains_raw(raw),
            x if x == ItemType::Area as u8 => self.areas.contains_raw(raw),
            x if x == ItemType::TextLabel as u8 => self.text_labels.contains_raw(raw),
            x if x == ItemType::MapIcon as u8 => self.map_icons.contains_raw(raw),
            x if x == ItemType::Checkpoint as u8 => self.checkpoints.contains_raw(raw),
            x if x == ItemType::RaceCheckpoint as u8 => self.race_checkpoints.contains_raw(raw),
            x if x == ItemType::Pickup as u8 => self.pickups.contains_raw(raw),
            x if x == ItemType::Actor as u8 => self.actors.contains_raw(raw),
            _ => false,
        }
    }

    pub fn toggle_item<I: StreamerItemId>(&mut self, player_id: i32, id: I, visible: bool) -> bool {
        let kind = I::kind_id();
        let raw = id.raw_bits();
        if !self.is_valid_item_raw(kind, raw) {
            return false;
        }
        let Some(pstate) = self.players.get_mut(&player_id) else {
            return false;
        };
        if pstate.is_kind_enabled(kind) {
            if visible {
                pstate.disabled_items.remove(&(kind, raw));
            } else {
                pstate.disabled_items.insert((kind, raw));
            }
        } else if visible {
            pstate.enabled_overrides.insert((kind, raw));
        } else {
            pstate.enabled_overrides.remove(&(kind, raw));
        }
        true
    }

    pub fn is_item_toggled<I: StreamerItemId>(&self, player_id: i32, id: I) -> Option<bool> {
        let kind = I::kind_id();
        let raw = id.raw_bits();
        if !self.is_valid_item_raw(kind, raw) {
            return None;
        }
        let pstate = self.players.get(&player_id)?;
        Some(pstate.is_item_enabled(kind, raw))
    }

    pub fn toggle_all_items(&mut self, player_id: i32, kind: ItemType, visible: bool) -> bool {
        let Some(pstate) = self.players.get_mut(&player_id) else {
            return false;
        };
        let k = kind as u8;
        pstate.disabled_items.retain(|&(item_k, _)| item_k != k);
        pstate.enabled_overrides.retain(|&(item_k, _)| item_k != k);
        if visible {
            pstate.disabled_kinds &= !(1 << k);
        } else {
            pstate.disabled_kinds |= 1 << k;
        }
        true
    }

    pub fn is_all_items_toggled(&self, player_id: i32, kind: ItemType) -> Option<bool> {
        let pstate = self.players.get(&player_id)?;
        Some(pstate.is_kind_enabled(kind as u8))
    }

    fn clear_item_toggles(&mut self, kind: ItemType, raw: u64) {
        let key = (kind as u8, raw);
        for pstate in self.players.values_mut() {
            pstate.disabled_items.remove(&key);
            pstate.enabled_overrides.remove(&key);
        }
    }

    pub fn set_extra<I: StreamerItemId, T: 'static>(&mut self, id: I, value: T) -> bool {
        let kind = I::kind_id();
        let raw = id.raw_bits();
        if !self.is_valid_item_raw(kind, raw) {
            return false;
        }
        self.extra_store.insert_u8(kind, raw, value);
        true
    }

    pub fn get_extra<I: StreamerItemId, T: 'static>(&self, id: I) -> Option<&T> {
        self.extra_store.get(I::kind_id(), id.raw_bits())
    }

    pub fn get_extra_mut<I: StreamerItemId, T: 'static>(&mut self, id: I) -> Option<&mut T> {
        self.extra_store.get_mut(I::kind_id(), id.raw_bits())
    }

    pub fn take_extra<I: StreamerItemId, T: 'static>(&mut self, id: I) -> Option<T> {
        self.extra_store.take(I::kind_id(), id.raw_bits())
    }

    pub fn remove_extra<I: StreamerItemId>(&mut self, id: I) -> bool {
        self.extra_store
            .remove_u8(I::kind_id(), id.raw_bits())
            .is_some()
    }

    pub fn create_object(&mut self, spec: DynamicObjectSpec) -> DynamicObjectId {
        let x = spec.pos.x;
        let y = spec.pos.y;
        let radius = spec.stream_distance.max(0.0);
        let id = self.objects.insert(DynamicObject::new(spec));
        self.object_grid.insert(id, x, y, radius);
        id
    }

    pub fn destroy_object(&mut self, id: DynamicObjectId) -> bool {
        if self.objects.remove(id).is_none() {
            return false;
        }
        self.extra_store.remove_raw(ItemType::Object, id.raw_bits());
        self.clear_item_toggles(ItemType::Object, id.raw_bits());
        self.moving_objects.remove(&id);
        self.attached_objects.remove(&id);
        self.object_grid.remove(id);

        // Detach any child objects that were attached to this object.
        self.scratch_attached.clear();
        self.scratch_attached
            .extend(self.attached_objects.iter().copied());
        for idx in 0..self.scratch_attached.len() {
            let child_id = self.scratch_attached[idx];
            if let Some(child) = self.objects.get_mut(child_id) {
                if matches!(
                    child.attachment,
                    Some(AttachmentTarget::DynamicObject { parent_id, .. }) if parent_id == id
                ) {
                    child.attachment = None;
                    child.recreate_rev = child.recreate_rev.wrapping_add(1);
                    self.attached_objects.remove(&child_id);
                }
            }
        }

        // Detach any areas that were attached to this object.
        self.scratch_area_ids.clear();
        self.scratch_area_ids
            .extend(self.attached_areas.iter().copied());
        for idx in 0..self.scratch_area_ids.len() {
            let area_id = self.scratch_area_ids[idx];
            if let Some(area) = self.areas.get_mut(area_id) {
                if matches!(
                    area.attachment,
                    Some(AttachmentTarget::DynamicObject { parent_id, .. }) if parent_id == id
                ) {
                    area.attachment = None;
                    area.base_shape = None;
                    self.attached_areas.remove(&area_id);
                }
            }
        }

        for pstate in self.players.values_mut() {
            if let Some(active) = pstate.active_objects.remove(&id) {
                pstate.engine_to_object.remove(&active.engine_key);
                self.backend
                    .destroy_player_object(pstate.handle, active.engine_obj);
            }
        }
        true
    }

    pub fn is_valid_object(&self, id: DynamicObjectId) -> bool {
        self.objects.contains(id)
    }

    pub fn object_count(&self) -> usize {
        self.objects.len()
    }

    pub fn get_object_spec(&self, id: DynamicObjectId) -> Option<&DynamicObjectSpec> {
        self.objects.get(id).map(|o| &o.spec)
    }

    pub fn set_object_pos(&mut self, id: DynamicObjectId, pos: Vector3) -> bool {
        let Some(obj) = self.objects.get_mut(id) else {
            return false;
        };
        let was_moving = obj.move_state.take().is_some();
        obj.spec.pos = pos;
        obj.transform_rev = obj.transform_rev.wrapping_add(1);
        let radius = obj.spec.stream_distance.max(0.0);
        if was_moving {
            self.moving_objects.remove(&id);
            for pstate in self.players.values() {
                if let Some(active) = pstate.active_objects.get(&id) {
                    self.backend.stop_player_object(&active.engine_obj);
                }
            }
        }
        self.object_grid.update(id, pos.x, pos.y, radius);
        true
    }

    pub fn move_object(
        &mut self,
        id: DynamicObjectId,
        target_pos: Vector3,
        speed: f32,
        target_rot: Option<Vector3>,
        now: Instant,
    ) -> Option<Duration> {
        if !speed.is_finite()
            || speed <= 0.0
            || !target_pos.x.is_finite()
            || !target_pos.y.is_finite()
            || !target_pos.z.is_finite()
        {
            return None;
        }

        let obj = self.objects.get_mut(id)?;
        let dx = target_pos.x - obj.spec.pos.x;
        let dy = target_pos.y - obj.spec.pos.y;
        let dz = target_pos.z - obj.spec.pos.z;
        let distance = (dx * dx + dy * dy + dz * dz).sqrt();
        if distance <= 1e-5 {
            return None;
        }

        let duration = Duration::from_secs_f32(distance / speed);
        let client_rot = target_rot.unwrap_or(NO_ROT_CHANGE);
        obj.move_state = Some(MoveState {
            start_pos: obj.spec.pos,
            target_pos,
            start_rot: obj.spec.rot,
            target_rot,
            speed,
            started_at: now,
            duration,
        });
        self.moving_objects.insert(id);

        for pstate in self.players.values() {
            if let Some(active) = pstate.active_objects.get(&id) {
                self.backend
                    .move_player_object(&active.engine_obj, target_pos, speed, client_rot);
            }
        }

        Some(duration)
    }

    pub fn stop_object(&mut self, id: DynamicObjectId) -> bool {
        let Some(obj) = self.objects.get_mut(id) else {
            return false;
        };
        if obj.move_state.take().is_none() {
            return false;
        }
        self.moving_objects.remove(&id);

        let pos = obj.spec.pos;
        let rot = obj.spec.rot;
        for pstate in self.players.values() {
            if let Some(active) = pstate.active_objects.get(&id) {
                self.backend.stop_player_object(&active.engine_obj);
                self.backend
                    .update_player_object_transform(&active.engine_obj, pos, rot);
            }
        }
        true
    }

    pub fn is_object_moving(&self, id: DynamicObjectId) -> bool {
        self.objects.get(id).is_some_and(|o| o.move_state.is_some())
    }

    pub fn set_object_material(
        &mut self,
        id: DynamicObjectId,
        index: i32,
        material: ObjectMaterial,
    ) -> bool {
        if !(0..MAX_MATERIAL_SLOTS).contains(&index) {
            return false;
        }
        let Some(obj) = self.objects.get_mut(id) else {
            return false;
        };
        obj.set_material(index, material);
        let stored = obj.get_material(index).expect("material was just inserted");

        for pstate in self.players.values() {
            if let Some(active) = pstate.active_objects.get(&id) {
                self.backend
                    .set_player_object_material(&active.engine_obj, index, stored);
            }
        }
        true
    }

    pub fn remove_object_material(&mut self, id: DynamicObjectId, index: i32) -> bool {
        if !(0..MAX_MATERIAL_SLOTS).contains(&index) {
            return false;
        }
        let Some(obj) = self.objects.get_mut(id) else {
            return false;
        };
        if !obj.remove_material(index) {
            return false;
        }
        obj.recreate_rev = obj.recreate_rev.wrapping_add(1);
        true
    }

    pub fn get_object_material(&self, id: DynamicObjectId, index: i32) -> Option<&ObjectMaterial> {
        self.objects.get(id)?.get_material(index)
    }

    pub fn attach_object_to_vehicle(
        &mut self,
        id: DynamicObjectId,
        vehicle_id: i32,
        offset: Vector3,
        rot: Vector3,
    ) -> bool {
        let Some(parent_pos) = self.backend.vehicle_pos(vehicle_id) else {
            return false;
        };
        self.set_attachment(
            id,
            AttachmentTarget::Vehicle {
                vehicle_id,
                offset,
                rot,
            },
            parent_pos,
        )
    }

    pub fn attach_object_to_player(
        &mut self,
        id: DynamicObjectId,
        player_id: i32,
        offset: Vector3,
        rot: Vector3,
    ) -> bool {
        let Some(parent_pos) = self.backend.player_pos(player_id) else {
            return false;
        };
        self.set_attachment(
            id,
            AttachmentTarget::Player {
                player_id,
                offset,
                rot,
            },
            parent_pos,
        )
    }

    pub fn attach_object_to_object(
        &mut self,
        id: DynamicObjectId,
        parent_id: DynamicObjectId,
        offset: Vector3,
        rot: Vector3,
    ) -> bool {
        if id == parent_id || !self.objects.contains(id) {
            return false;
        }
        let Some(parent_pos) = self.objects.get(parent_id).map(|p| p.spec.pos) else {
            return false;
        };

        // Guard against cycles in DynamicObject -> DynamicObject attachment chains.
        let mut cursor = Some(parent_id);
        let mut steps = 0usize;
        while let Some(curr) = cursor {
            if curr == id || steps > self.objects.len() {
                return false;
            }
            steps += 1;
            cursor = match self.objects.get(curr).and_then(|o| o.attachment) {
                Some(AttachmentTarget::DynamicObject { parent_id: p, .. }) => Some(p),
                _ => None,
            };
        }

        self.set_attachment(
            id,
            AttachmentTarget::DynamicObject {
                parent_id,
                offset,
                rot,
            },
            parent_pos,
        )
    }

    pub fn detach_object(&mut self, id: DynamicObjectId) -> bool {
        let Some(obj) = self.objects.get_mut(id) else {
            return false;
        };
        if obj.attachment.take().is_none() {
            return false;
        }
        self.attached_objects.remove(&id);
        obj.recreate_rev = obj.recreate_rev.wrapping_add(1);
        true
    }

    pub fn get_object_attachment(&self, id: DynamicObjectId) -> Option<AttachmentTarget> {
        self.objects.get(id)?.attachment
    }

    pub fn create_area(&mut self, spec: DynamicAreaSpec) -> DynamicAreaId {
        let (min_x, min_y, max_x, max_y) = spec.shape.aabb_2d();
        let id = self.areas.insert(DynamicArea::new(spec));
        self.area_grid.insert(id, min_x, min_y, max_x, max_y);
        id
    }

    pub fn destroy_area(&mut self, id: DynamicAreaId) -> bool {
        if self.areas.remove(id).is_none() {
            return false;
        }
        self.extra_store.remove_raw(ItemType::Area, id.raw_bits());
        self.clear_item_toggles(ItemType::Area, id.raw_bits());
        self.attached_areas.remove(&id);
        self.area_grid.remove(id);
        for pstate in self.players.values_mut() {
            pstate.active_areas.remove(&id);
        }
        true
    }

    pub fn is_valid_area(&self, id: DynamicAreaId) -> bool {
        self.areas.contains(id)
    }

    pub fn area_count(&self) -> usize {
        self.areas.len()
    }

    pub fn get_area_spec(&self, id: DynamicAreaId) -> Option<&DynamicAreaSpec> {
        self.areas.get(id).map(|a| &a.spec)
    }

    pub fn set_area_shape(&mut self, id: DynamicAreaId, shape: AreaShape) -> bool {
        let Some(area) = self.areas.get_mut(id) else {
            return false;
        };
        let (min_x, min_y, max_x, max_y) = shape.aabb_2d();
        area.spec.shape = shape;
        if area.attachment.is_some() {
            area.base_shape = Some(area.spec.shape.clone());
        }
        self.area_grid.update(id, min_x, min_y, max_x, max_y);
        true
    }

    pub fn set_area_worlds(&mut self, id: DynamicAreaId, worlds: Filter<i32>) -> bool {
        let Some(area) = self.areas.get_mut(id) else {
            return false;
        };
        area.spec.worlds = worlds;
        true
    }

    pub fn set_area_interiors(&mut self, id: DynamicAreaId, interiors: Filter<i32>) -> bool {
        let Some(area) = self.areas.get_mut(id) else {
            return false;
        };
        area.spec.interiors = interiors;
        true
    }

    pub fn set_area_players(&mut self, id: DynamicAreaId, players: Filter<i32>) -> bool {
        let Some(area) = self.areas.get_mut(id) else {
            return false;
        };
        area.spec.players = players;
        true
    }

    pub fn set_area_priority(&mut self, id: DynamicAreaId, priority: i32) -> bool {
        let Some(area) = self.areas.get_mut(id) else {
            return false;
        };
        area.spec.priority = priority;
        true
    }

    pub fn attach_area_to_vehicle(
        &mut self,
        id: DynamicAreaId,
        vehicle_id: i32,
        offset: Vector3,
    ) -> bool {
        let Some(parent_pos) = self.backend.vehicle_pos(vehicle_id) else {
            return false;
        };
        self.set_area_attachment(
            id,
            AttachmentTarget::Vehicle {
                vehicle_id,
                offset,
                rot: Vector3::default(),
            },
            parent_pos + offset,
        )
    }

    pub fn attach_area_to_player(
        &mut self,
        id: DynamicAreaId,
        player_id: i32,
        offset: Vector3,
    ) -> bool {
        let Some(parent_pos) = self.backend.player_pos(player_id) else {
            return false;
        };
        self.set_area_attachment(
            id,
            AttachmentTarget::Player {
                player_id,
                offset,
                rot: Vector3::default(),
            },
            parent_pos + offset,
        )
    }

    pub fn attach_area_to_object(
        &mut self,
        id: DynamicAreaId,
        parent_id: DynamicObjectId,
        offset: Vector3,
    ) -> bool {
        let Some(parent_pos) = self.objects.get(parent_id).map(|o| o.spec.pos) else {
            return false;
        };
        self.set_area_attachment(
            id,
            AttachmentTarget::DynamicObject {
                parent_id,
                offset,
                rot: Vector3::default(),
            },
            parent_pos + offset,
        )
    }

    pub fn detach_area(&mut self, id: DynamicAreaId) -> bool {
        let Some(area) = self.areas.get_mut(id) else {
            return false;
        };
        if area.attachment.take().is_none() {
            return false;
        }
        area.base_shape = None;
        self.attached_areas.remove(&id);
        true
    }

    fn set_area_attachment(
        &mut self,
        id: DynamicAreaId,
        target: AttachmentTarget,
        anchor: Vector3,
    ) -> bool {
        let Some(area) = self.areas.get_mut(id) else {
            return false;
        };
        let base = area
            .base_shape
            .get_or_insert_with(|| area.spec.shape.clone())
            .clone();
        area.attachment = Some(target);
        area.spec.shape = base.reanchored_at(anchor);
        let (min_x, min_y, max_x, max_y) = area.spec.shape.aabb_2d();
        self.attached_areas.insert(id);
        self.area_grid.update(id, min_x, min_y, max_x, max_y);
        true
    }

    pub fn is_player_in_area(&self, player_id: i32, area_id: DynamicAreaId) -> bool {
        self.players
            .get(&player_id)
            .is_some_and(|p| p.active_areas.contains(&area_id))
    }

    pub fn is_player_in_any_area(&self, player_id: i32) -> bool {
        self.players
            .get(&player_id)
            .is_some_and(|p| !p.active_areas.is_empty())
    }

    pub fn player_areas(&self, player_id: i32) -> Vec<DynamicAreaId> {
        self.players
            .get(&player_id)
            .map(|p| p.active_areas.iter().copied().collect())
            .unwrap_or_default()
    }

    pub fn is_point_in_area(&self, area_id: DynamicAreaId, point: Vector3) -> bool {
        self.areas
            .get(area_id)
            .is_some_and(|a| a.spec.shape.contains(point))
    }

    pub fn areas_for_point(&self, point: Vector3) -> Vec<DynamicAreaId> {
        let mut candidates = Vec::new();
        self.area_grid
            .query_point(point.x, point.y, &mut candidates);
        candidates.retain(|&id| {
            self.areas
                .get(id)
                .is_some_and(|a| a.spec.shape.contains(point))
        });
        candidates.sort_by(|&a, &b| {
            let pa = self.areas.get(a).map_or(0, |x| x.spec.priority);
            let pb = self.areas.get(b).map_or(0, |x| x.spec.priority);
            pb.cmp(&pa)
        });
        candidates
    }

    pub fn create_text_label(&mut self, spec: DynamicTextLabelSpec) -> DynamicTextLabelId {
        let mut label = DynamicTextLabel::new(spec);
        let initial_world = match label.spec.attachment {
            Some(TextLabelAttachment::Player(pid)) => self.backend.player_pos(pid),
            Some(TextLabelAttachment::Vehicle(vid)) => self.backend.vehicle_pos(vid),
            None => None,
        };
        if let Some(pos) = initial_world {
            label.world_pos = pos;
        }
        let x = label.world_pos.x;
        let y = label.world_pos.y;
        let radius = label.spec.stream_distance.max(0.0);
        let has_attach = label.spec.attachment.is_some();
        let id = self.text_labels.insert(label);
        self.text_label_grid.insert(id, x, y, radius);
        if has_attach {
            self.attached_text_labels.insert(id);
        }
        id
    }

    pub fn destroy_text_label(&mut self, id: DynamicTextLabelId) -> bool {
        if self.text_labels.remove(id).is_none() {
            return false;
        }
        self.extra_store
            .remove_raw(ItemType::TextLabel, id.raw_bits());
        self.clear_item_toggles(ItemType::TextLabel, id.raw_bits());
        self.attached_text_labels.remove(&id);
        self.text_label_grid.remove(id);
        for pstate in self.players.values_mut() {
            if let Some(active) = pstate.active_text_labels.remove(&id) {
                self.backend
                    .destroy_player_text_label(pstate.handle, active.engine_label);
            }
        }
        true
    }

    pub fn is_valid_text_label(&self, id: DynamicTextLabelId) -> bool {
        self.text_labels.contains(id)
    }

    pub fn text_label_count(&self) -> usize {
        self.text_labels.len()
    }

    pub fn update_text_label_text(
        &mut self,
        id: DynamicTextLabelId,
        colour: Colour,
        text: impl Into<String>,
    ) -> bool {
        let Some(label) = self.text_labels.get_mut(id) else {
            return false;
        };
        label.spec.colour = colour;
        label.spec.text = text.into();
        label.text_rev = label.text_rev.wrapping_add(1);
        for pstate in self.players.values_mut() {
            if let Some(active) = pstate.active_text_labels.get_mut(&id) {
                self.backend.update_player_text_label(
                    &active.engine_label,
                    label.spec.colour,
                    &label.spec.text,
                );
                active.text_rev = label.text_rev;
            }
        }
        true
    }

    pub fn set_text_label_pos(&mut self, id: DynamicTextLabelId, pos: Vector3) -> bool {
        let Some(label) = self.text_labels.get_mut(id) else {
            return false;
        };
        label.spec.pos = pos;
        if label.spec.attachment.is_none() {
            label.world_pos = pos;
            let radius = label.spec.stream_distance.max(0.0);
            self.text_label_grid.update(id, pos.x, pos.y, radius);
        }
        label.recreate_rev = label.recreate_rev.wrapping_add(1);
        true
    }

    pub fn set_text_label_worlds(&mut self, id: DynamicTextLabelId, worlds: Filter<i32>) -> bool {
        let Some(label) = self.text_labels.get_mut(id) else {
            return false;
        };
        label.spec.worlds = worlds;
        true
    }

    pub fn set_text_label_interiors(
        &mut self,
        id: DynamicTextLabelId,
        interiors: Filter<i32>,
    ) -> bool {
        let Some(label) = self.text_labels.get_mut(id) else {
            return false;
        };
        label.spec.interiors = interiors;
        true
    }

    pub fn set_text_label_players(&mut self, id: DynamicTextLabelId, players: Filter<i32>) -> bool {
        let Some(label) = self.text_labels.get_mut(id) else {
            return false;
        };
        label.spec.players = players;
        true
    }

    pub fn set_text_label_priority(&mut self, id: DynamicTextLabelId, priority: i32) -> bool {
        let Some(label) = self.text_labels.get_mut(id) else {
            return false;
        };
        label.spec.priority = priority;
        true
    }

    pub fn is_text_label_streamed_for(&self, player_id: i32, id: DynamicTextLabelId) -> bool {
        self.players
            .get(&player_id)
            .is_some_and(|p| p.active_text_labels.contains_key(&id))
    }

    pub fn streamed_text_label_count_for(&self, player_id: i32) -> usize {
        self.players
            .get(&player_id)
            .map_or(0, |p| p.active_text_labels.len())
    }

    pub fn create_map_icon(&mut self, spec: DynamicMapIconSpec) -> DynamicMapIconId {
        let x = spec.pos.x;
        let y = spec.pos.y;
        let radius = spec.stream_distance.max(0.0);
        let id = self.map_icons.insert(DynamicMapIcon::new(spec));
        self.map_icon_grid.insert(id, x, y, radius);
        id
    }

    pub fn destroy_map_icon(&mut self, id: DynamicMapIconId) -> bool {
        if self.map_icons.remove(id).is_none() {
            return false;
        }
        self.extra_store
            .remove_raw(ItemType::MapIcon, id.raw_bits());
        self.clear_item_toggles(ItemType::MapIcon, id.raw_bits());
        self.map_icon_grid.remove(id);
        for pstate in self.players.values_mut() {
            if let Some(active) = pstate.active_map_icons.remove(&id) {
                self.backend
                    .remove_player_map_icon(pstate.handle, active.slot);
                pstate.free_map_icon_slots.push(active.slot);
            }
        }
        true
    }

    pub fn is_valid_map_icon(&self, id: DynamicMapIconId) -> bool {
        self.map_icons.contains(id)
    }

    pub fn map_icon_count(&self) -> usize {
        self.map_icons.len()
    }

    pub fn set_map_icon_pos(&mut self, id: DynamicMapIconId, pos: Vector3) -> bool {
        let Some(icon) = self.map_icons.get_mut(id) else {
            return false;
        };
        icon.spec.pos = pos;
        icon.rev = icon.rev.wrapping_add(1);
        let radius = icon.spec.stream_distance.max(0.0);
        self.map_icon_grid.update(id, pos.x, pos.y, radius);
        true
    }

    pub fn set_map_icon_worlds(&mut self, id: DynamicMapIconId, worlds: Filter<i32>) -> bool {
        let Some(icon) = self.map_icons.get_mut(id) else {
            return false;
        };
        icon.spec.worlds = worlds;
        true
    }

    pub fn set_map_icon_interiors(&mut self, id: DynamicMapIconId, interiors: Filter<i32>) -> bool {
        let Some(icon) = self.map_icons.get_mut(id) else {
            return false;
        };
        icon.spec.interiors = interiors;
        true
    }

    pub fn set_map_icon_players(&mut self, id: DynamicMapIconId, players: Filter<i32>) -> bool {
        let Some(icon) = self.map_icons.get_mut(id) else {
            return false;
        };
        icon.spec.players = players;
        true
    }

    pub fn set_map_icon_priority(&mut self, id: DynamicMapIconId, priority: i32) -> bool {
        let Some(icon) = self.map_icons.get_mut(id) else {
            return false;
        };
        icon.spec.priority = priority;
        true
    }

    pub fn is_map_icon_streamed_for(&self, player_id: i32, id: DynamicMapIconId) -> bool {
        self.players
            .get(&player_id)
            .is_some_and(|p| p.active_map_icons.contains_key(&id))
    }

    pub fn streamed_map_icon_count_for(&self, player_id: i32) -> usize {
        self.players
            .get(&player_id)
            .map_or(0, |p| p.active_map_icons.len())
    }

    pub fn create_checkpoint(&mut self, spec: DynamicCheckpointSpec) -> DynamicCheckpointId {
        let x = spec.pos.x;
        let y = spec.pos.y;
        let radius = spec.stream_distance.max(0.0);
        let id = self.checkpoints.insert(DynamicCheckpoint::new(spec));
        self.checkpoint_grid.insert(id, x, y, radius);
        id
    }

    pub fn destroy_checkpoint(&mut self, id: DynamicCheckpointId) -> bool {
        if self.checkpoints.remove(id).is_none() {
            return false;
        }
        self.extra_store
            .remove_raw(ItemType::Checkpoint, id.raw_bits());
        self.clear_item_toggles(ItemType::Checkpoint, id.raw_bits());
        self.checkpoint_grid.remove(id);
        for pstate in self.players.values_mut() {
            if matches!(pstate.active_checkpoint, Some((active_id, _)) if active_id == id) {
                pstate.active_checkpoint = None;
                pstate.in_checkpoint = false;
                self.backend.disable_player_checkpoint(pstate.handle);
            }
        }
        true
    }

    pub fn is_valid_checkpoint(&self, id: DynamicCheckpointId) -> bool {
        self.checkpoints.contains(id)
    }

    pub fn checkpoint_count(&self) -> usize {
        self.checkpoints.len()
    }

    pub fn set_checkpoint_pos(&mut self, id: DynamicCheckpointId, pos: Vector3) -> bool {
        let Some(cp) = self.checkpoints.get_mut(id) else {
            return false;
        };
        cp.spec.pos = pos;
        cp.rev = cp.rev.wrapping_add(1);
        let radius = cp.spec.stream_distance.max(0.0);
        self.checkpoint_grid.update(id, pos.x, pos.y, radius);
        true
    }

    pub fn set_checkpoint_size(&mut self, id: DynamicCheckpointId, size: f32) -> bool {
        let Some(cp) = self.checkpoints.get_mut(id) else {
            return false;
        };
        cp.spec.size = size;
        cp.rev = cp.rev.wrapping_add(1);
        true
    }

    pub fn set_checkpoint_worlds(&mut self, id: DynamicCheckpointId, worlds: Filter<i32>) -> bool {
        let Some(cp) = self.checkpoints.get_mut(id) else {
            return false;
        };
        cp.spec.worlds = worlds;
        true
    }

    pub fn set_checkpoint_interiors(
        &mut self,
        id: DynamicCheckpointId,
        interiors: Filter<i32>,
    ) -> bool {
        let Some(cp) = self.checkpoints.get_mut(id) else {
            return false;
        };
        cp.spec.interiors = interiors;
        true
    }

    pub fn set_checkpoint_players(
        &mut self,
        id: DynamicCheckpointId,
        players: Filter<i32>,
    ) -> bool {
        let Some(cp) = self.checkpoints.get_mut(id) else {
            return false;
        };
        cp.spec.players = players;
        true
    }

    pub fn visible_checkpoint_for(&self, player_id: i32) -> Option<DynamicCheckpointId> {
        self.players
            .get(&player_id)?
            .active_checkpoint
            .map(|(id, _)| id)
    }

    pub fn is_player_in_checkpoint(&self, player_id: i32, id: DynamicCheckpointId) -> bool {
        self.players.get(&player_id).is_some_and(|p| {
            p.in_checkpoint
                && matches!(p.active_checkpoint, Some((active_id, _)) if active_id == id)
        })
    }

    pub fn on_player_checkpoint_state(
        &mut self,
        player_id: i32,
        entered: bool,
    ) -> Option<DynamicCheckpointId> {
        let pstate = self.players.get_mut(&player_id)?;
        let (id, _) = pstate.active_checkpoint?;
        pstate.in_checkpoint = entered;
        Some(id)
    }

    pub fn create_race_checkpoint(
        &mut self,
        spec: DynamicRaceCheckpointSpec,
    ) -> DynamicRaceCheckpointId {
        let x = spec.pos.x;
        let y = spec.pos.y;
        let radius = spec.stream_distance.max(0.0);
        let id = self
            .race_checkpoints
            .insert(DynamicRaceCheckpoint::new(spec));
        self.race_checkpoint_grid.insert(id, x, y, radius);
        id
    }

    pub fn destroy_race_checkpoint(&mut self, id: DynamicRaceCheckpointId) -> bool {
        if self.race_checkpoints.remove(id).is_none() {
            return false;
        }
        self.extra_store
            .remove_raw(ItemType::RaceCheckpoint, id.raw_bits());
        self.clear_item_toggles(ItemType::RaceCheckpoint, id.raw_bits());
        self.race_checkpoint_grid.remove(id);
        for pstate in self.players.values_mut() {
            if matches!(pstate.active_race_checkpoint, Some((active_id, _)) if active_id == id) {
                pstate.active_race_checkpoint = None;
                pstate.in_race_checkpoint = false;
                self.backend.disable_player_race_checkpoint(pstate.handle);
            }
        }
        true
    }

    pub fn is_valid_race_checkpoint(&self, id: DynamicRaceCheckpointId) -> bool {
        self.race_checkpoints.contains(id)
    }

    pub fn race_checkpoint_count(&self) -> usize {
        self.race_checkpoints.len()
    }

    pub fn set_race_checkpoint_pos(&mut self, id: DynamicRaceCheckpointId, pos: Vector3) -> bool {
        let Some(cp) = self.race_checkpoints.get_mut(id) else {
            return false;
        };
        cp.spec.pos = pos;
        cp.rev = cp.rev.wrapping_add(1);
        let radius = cp.spec.stream_distance.max(0.0);
        self.race_checkpoint_grid.update(id, pos.x, pos.y, radius);
        true
    }

    pub fn set_race_checkpoint_next_pos(
        &mut self,
        id: DynamicRaceCheckpointId,
        next_pos: Vector3,
    ) -> bool {
        let Some(cp) = self.race_checkpoints.get_mut(id) else {
            return false;
        };
        cp.spec.next_pos = next_pos;
        cp.rev = cp.rev.wrapping_add(1);
        true
    }

    pub fn set_race_checkpoint_worlds(
        &mut self,
        id: DynamicRaceCheckpointId,
        worlds: Filter<i32>,
    ) -> bool {
        let Some(cp) = self.race_checkpoints.get_mut(id) else {
            return false;
        };
        cp.spec.worlds = worlds;
        true
    }

    pub fn set_race_checkpoint_interiors(
        &mut self,
        id: DynamicRaceCheckpointId,
        interiors: Filter<i32>,
    ) -> bool {
        let Some(cp) = self.race_checkpoints.get_mut(id) else {
            return false;
        };
        cp.spec.interiors = interiors;
        true
    }

    pub fn set_race_checkpoint_players(
        &mut self,
        id: DynamicRaceCheckpointId,
        players: Filter<i32>,
    ) -> bool {
        let Some(cp) = self.race_checkpoints.get_mut(id) else {
            return false;
        };
        cp.spec.players = players;
        true
    }

    pub fn visible_race_checkpoint_for(&self, player_id: i32) -> Option<DynamicRaceCheckpointId> {
        self.players
            .get(&player_id)?
            .active_race_checkpoint
            .map(|(id, _)| id)
    }

    pub fn is_player_in_race_checkpoint(
        &self,
        player_id: i32,
        id: DynamicRaceCheckpointId,
    ) -> bool {
        self.players.get(&player_id).is_some_and(|p| {
            p.in_race_checkpoint
                && matches!(p.active_race_checkpoint, Some((active_id, _)) if active_id == id)
        })
    }

    pub fn on_player_race_checkpoint_state(
        &mut self,
        player_id: i32,
        entered: bool,
    ) -> Option<DynamicRaceCheckpointId> {
        let pstate = self.players.get_mut(&player_id)?;
        let (id, _) = pstate.active_race_checkpoint?;
        pstate.in_race_checkpoint = entered;
        Some(id)
    }

    pub fn create_pickup(&mut self, spec: DynamicPickupSpec) -> DynamicPickupId {
        let x = spec.pos.x;
        let y = spec.pos.y;
        let radius = spec.stream_distance.max(0.0);
        let id = self.pickups.insert(DynamicPickup::new(spec));
        self.pickup_grid.insert(id, x, y, radius);
        id
    }

    pub fn destroy_pickup(&mut self, id: DynamicPickupId) -> bool {
        if self.pickups.remove(id).is_none() {
            return false;
        }
        self.extra_store.remove_raw(ItemType::Pickup, id.raw_bits());
        self.clear_item_toggles(ItemType::Pickup, id.raw_bits());
        self.pickup_grid.remove(id);
        if let Some(active) = self.active_pickups.remove(&id) {
            self.engine_to_pickup.remove(&active.engine_key);
            self.backend.destroy_pickup(active.handle);
        }
        true
    }

    pub fn is_valid_pickup(&self, id: DynamicPickupId) -> bool {
        self.pickups.contains(id)
    }

    pub fn pickup_count(&self) -> usize {
        self.pickups.len()
    }

    pub fn streamed_pickup_count(&self) -> usize {
        self.active_pickups.len()
    }

    pub fn is_pickup_streamed(&self, id: DynamicPickupId) -> bool {
        self.active_pickups.contains_key(&id)
    }

    pub fn resolve_engine_pickup(&self, engine_key: usize) -> Option<DynamicPickupId> {
        self.engine_to_pickup.get(&engine_key).copied()
    }

    pub fn set_pickup_pos(&mut self, id: DynamicPickupId, pos: Vector3) -> bool {
        let Some(p) = self.pickups.get_mut(id) else {
            return false;
        };
        p.spec.pos = pos;
        p.recreate_rev = p.recreate_rev.wrapping_add(1);
        let radius = p.spec.stream_distance.max(0.0);
        self.pickup_grid.update(id, pos.x, pos.y, radius);
        true
    }

    pub fn set_pickup_model(&mut self, id: DynamicPickupId, model_id: i32) -> bool {
        let Some(p) = self.pickups.get_mut(id) else {
            return false;
        };
        p.spec.model_id = model_id;
        p.recreate_rev = p.recreate_rev.wrapping_add(1);
        true
    }

    pub fn set_pickup_type(&mut self, id: DynamicPickupId, pickup_type: i32) -> bool {
        let Some(p) = self.pickups.get_mut(id) else {
            return false;
        };
        p.spec.pickup_type = pickup_type;
        p.recreate_rev = p.recreate_rev.wrapping_add(1);
        true
    }

    pub fn set_pickup_worlds(&mut self, id: DynamicPickupId, worlds: Filter<i32>) -> bool {
        let Some(p) = self.pickups.get_mut(id) else {
            return false;
        };
        p.spec.worlds = worlds;
        p.recreate_rev = p.recreate_rev.wrapping_add(1);
        true
    }

    pub fn set_pickup_interiors(&mut self, id: DynamicPickupId, interiors: Filter<i32>) -> bool {
        let Some(p) = self.pickups.get_mut(id) else {
            return false;
        };
        p.spec.interiors = interiors;
        true
    }

    pub fn set_pickup_players(&mut self, id: DynamicPickupId, players: Filter<i32>) -> bool {
        let Some(p) = self.pickups.get_mut(id) else {
            return false;
        };
        p.spec.players = players;
        true
    }

    pub fn set_pickup_priority(&mut self, id: DynamicPickupId, priority: i32) -> bool {
        let Some(p) = self.pickups.get_mut(id) else {
            return false;
        };
        p.spec.priority = priority;
        true
    }

    pub fn create_actor(&mut self, spec: DynamicActorSpec) -> DynamicActorId {
        let x = spec.pos.x;
        let y = spec.pos.y;
        let radius = spec.stream_distance.max(0.0);
        let id = self.actors.insert(DynamicActor::new(spec));
        self.actor_grid.insert(id, x, y, radius);
        id
    }

    pub fn destroy_actor(&mut self, id: DynamicActorId) -> bool {
        if self.actors.remove(id).is_none() {
            return false;
        }
        self.extra_store.remove_raw(ItemType::Actor, id.raw_bits());
        self.clear_item_toggles(ItemType::Actor, id.raw_bits());
        self.actor_grid.remove(id);
        if let Some(active) = self.active_actors.remove(&id) {
            self.engine_to_actor.remove(&active.engine_key);
            self.backend.destroy_actor(active.handle);
        }
        true
    }

    pub fn is_valid_actor(&self, id: DynamicActorId) -> bool {
        self.actors.contains(id)
    }

    pub fn actor_count(&self) -> usize {
        self.actors.len()
    }

    pub fn streamed_actor_count(&self) -> usize {
        self.active_actors.len()
    }

    pub fn is_actor_streamed(&self, id: DynamicActorId) -> bool {
        self.active_actors.contains_key(&id)
    }

    pub fn resolve_engine_actor(&self, engine_key: usize) -> Option<DynamicActorId> {
        self.engine_to_actor.get(&engine_key).copied()
    }

    pub fn set_actor_pos(&mut self, id: DynamicActorId, pos: Vector3) -> bool {
        let Some(a) = self.actors.get_mut(id) else {
            return false;
        };
        a.spec.pos = pos;
        a.recreate_rev = a.recreate_rev.wrapping_add(1);
        let radius = a.spec.stream_distance.max(0.0);
        self.actor_grid.update(id, pos.x, pos.y, radius);
        true
    }

    pub fn set_actor_facing_angle(&mut self, id: DynamicActorId, angle: f32) -> bool {
        let Some(a) = self.actors.get_mut(id) else {
            return false;
        };
        a.spec.facing_angle = angle;
        a.recreate_rev = a.recreate_rev.wrapping_add(1);
        true
    }

    pub fn set_actor_skin(&mut self, id: DynamicActorId, skin: i32) -> bool {
        let Some(a) = self.actors.get_mut(id) else {
            return false;
        };
        a.spec.skin = skin;
        a.recreate_rev = a.recreate_rev.wrapping_add(1);
        true
    }

    pub fn set_actor_invulnerable(&mut self, id: DynamicActorId, invulnerable: bool) -> bool {
        let Some(a) = self.actors.get_mut(id) else {
            return false;
        };
        a.spec.invulnerable = invulnerable;
        a.recreate_rev = a.recreate_rev.wrapping_add(1);
        true
    }

    pub fn set_actor_health(&mut self, id: DynamicActorId, health: f32) -> bool {
        let Some(a) = self.actors.get_mut(id) else {
            return false;
        };
        a.spec.health = health;
        a.recreate_rev = a.recreate_rev.wrapping_add(1);
        true
    }

    pub fn set_actor_animation(
        &mut self,
        id: DynamicActorId,
        animation: Option<AnimationData>,
    ) -> bool {
        let Some(a) = self.actors.get_mut(id) else {
            return false;
        };
        a.spec.animation = animation;
        a.anim_rev = a.anim_rev.wrapping_add(1);
        true
    }

    pub fn set_actor_worlds(&mut self, id: DynamicActorId, worlds: Filter<i32>) -> bool {
        let Some(a) = self.actors.get_mut(id) else {
            return false;
        };
        a.spec.worlds = worlds;
        a.recreate_rev = a.recreate_rev.wrapping_add(1);
        true
    }

    pub fn set_actor_interiors(&mut self, id: DynamicActorId, interiors: Filter<i32>) -> bool {
        let Some(a) = self.actors.get_mut(id) else {
            return false;
        };
        a.spec.interiors = interiors;
        true
    }

    pub fn set_actor_players(&mut self, id: DynamicActorId, players: Filter<i32>) -> bool {
        let Some(a) = self.actors.get_mut(id) else {
            return false;
        };
        a.spec.players = players;
        true
    }

    pub fn set_actor_priority(&mut self, id: DynamicActorId, priority: i32) -> bool {
        let Some(a) = self.actors.get_mut(id) else {
            return false;
        };
        a.spec.priority = priority;
        true
    }

    fn set_attachment(
        &mut self,
        id: DynamicObjectId,
        target: AttachmentTarget,
        parent_pos: Vector3,
    ) -> bool {
        let Some(obj) = self.objects.get_mut(id) else {
            return false;
        };
        obj.move_state = None;
        self.moving_objects.remove(&id);
        obj.attachment = Some(target);
        obj.spec.pos = parent_pos;
        let radius = obj.spec.stream_distance.max(0.0);
        self.attached_objects.insert(id);
        self.object_grid
            .update(id, parent_pos.x, parent_pos.y, radius);

        for pstate in self.players.values() {
            if let Some(active) = pstate.active_objects.get(&id) {
                apply_attachment(&mut self.backend, pstate, &active.engine_obj, target);
            }
        }
        true
    }

    pub fn set_object_rot(&mut self, id: DynamicObjectId, rot: Vector3) -> bool {
        let Some(obj) = self.objects.get_mut(id) else {
            return false;
        };
        obj.spec.rot = rot;
        obj.transform_rev = obj.transform_rev.wrapping_add(1);
        true
    }

    pub fn set_object_model(&mut self, id: DynamicObjectId, model_id: i32) -> bool {
        let Some(obj) = self.objects.get_mut(id) else {
            return false;
        };
        obj.spec.model_id = model_id;
        obj.recreate_rev = obj.recreate_rev.wrapping_add(1);
        true
    }

    pub fn set_object_stream_distance(&mut self, id: DynamicObjectId, distance: f32) -> bool {
        let Some(obj) = self.objects.get_mut(id) else {
            return false;
        };
        obj.spec.stream_distance = distance;
        let x = obj.spec.pos.x;
        let y = obj.spec.pos.y;
        self.object_grid.update(id, x, y, distance.max(0.0));
        true
    }

    pub fn set_object_worlds(&mut self, id: DynamicObjectId, worlds: Filter<i32>) -> bool {
        let Some(obj) = self.objects.get_mut(id) else {
            return false;
        };
        obj.spec.worlds = worlds;
        true
    }

    pub fn set_object_interiors(&mut self, id: DynamicObjectId, interiors: Filter<i32>) -> bool {
        let Some(obj) = self.objects.get_mut(id) else {
            return false;
        };
        obj.spec.interiors = interiors;
        true
    }

    pub fn set_object_players(&mut self, id: DynamicObjectId, players: Filter<i32>) -> bool {
        let Some(obj) = self.objects.get_mut(id) else {
            return false;
        };
        obj.spec.players = players;
        true
    }

    pub fn set_object_priority(&mut self, id: DynamicObjectId, priority: i32) -> bool {
        let Some(obj) = self.objects.get_mut(id) else {
            return false;
        };
        obj.spec.priority = priority;
        true
    }

    pub fn resolve_engine_object(
        &self,
        player_id: i32,
        engine_key: usize,
    ) -> Option<DynamicObjectId> {
        self.players
            .get(&player_id)?
            .engine_to_object
            .get(&engine_key)
            .copied()
    }

    pub fn is_object_streamed_for(&self, player_id: i32, id: DynamicObjectId) -> bool {
        self.players
            .get(&player_id)
            .is_some_and(|p| p.active_objects.contains_key(&id))
    }

    pub fn streamed_object_count_for(&self, player_id: i32) -> usize {
        self.players
            .get(&player_id)
            .map_or(0, |p| p.active_objects.len())
    }

    pub fn get_player_engine_object(
        &self,
        player_id: i32,
        id: DynamicObjectId,
    ) -> Option<&B::ObjectHandle> {
        self.players
            .get(&player_id)?
            .active_objects
            .get(&id)
            .map(|a| &a.engine_obj)
    }

    /// Advances moving objects, syncs attached positions, and runs scheduled streaming updates.
    pub fn tick_at(&mut self, now: Instant) -> TickEvents<B::PlayerHandle> {
        let moved_objects = self.advance_moving_objects(now);
        self.sync_attached_objects();
        self.sync_attached_areas();
        self.sync_attached_text_labels();

        self.scratch_player_ids.clear();
        let total_players = self.player_order.len();
        if total_players > 0 {
            let budget = self.config.max_players_per_tick.unwrap_or(usize::MAX);
            let mut checked = 0usize;
            let mut updated = 0usize;
            let mut cursor = self.player_cursor % total_players;
            while checked < total_players && updated < budget {
                let pid = self.player_order[cursor];
                let due = self.players.get(&pid).is_some_and(|p| match p.last_update {
                    None => true,
                    Some(last) => {
                        now.saturating_duration_since(last) >= self.config.update_interval
                    }
                });
                if due {
                    self.scratch_player_ids.push(pid);
                    updated += 1;
                }
                cursor = (cursor + 1) % total_players;
                checked += 1;
            }
            self.player_cursor = cursor;
        }

        for idx in 0..self.scratch_player_ids.len() {
            let pid = self.scratch_player_ids[idx];
            self.run_player_update(pid, now, None);
        }

        let global_due = match self.last_global_update {
            None => true,
            Some(last) => now.saturating_duration_since(last) >= self.config.update_interval,
        };
        if global_due {
            self.update_global_pools(now, None);
        }

        TickEvents {
            moved_objects,
            area_transitions: std::mem::take(&mut self.pending_area_events),
        }
    }

    fn advance_moving_objects(&mut self, now: Instant) -> Vec<DynamicObjectId> {
        if self.moving_objects.is_empty() {
            return Vec::new();
        }

        self.scratch_moving.clear();
        self.scratch_moving
            .extend(self.moving_objects.iter().copied());
        let mut finished = Vec::new();

        for idx in 0..self.scratch_moving.len() {
            let id = self.scratch_moving[idx];
            let Some(obj) = self.objects.get_mut(id) else {
                self.moving_objects.remove(&id);
                continue;
            };
            let Some(m) = obj.move_state else {
                self.moving_objects.remove(&id);
                continue;
            };

            let elapsed = now.saturating_duration_since(m.started_at);
            if elapsed >= m.duration {
                obj.spec.pos = m.target_pos;
                if let Some(tr) = m.target_rot {
                    obj.spec.rot = tr;
                }
                obj.move_state = None;
                let radius = obj.spec.stream_distance.max(0.0);
                self.moving_objects.remove(&id);
                self.object_grid
                    .update(id, m.target_pos.x, m.target_pos.y, radius);
                finished.push(id);
            } else {
                let t = elapsed.as_secs_f32() / m.duration.as_secs_f32();
                let pos = lerp_vec3(m.start_pos, m.target_pos, t);
                obj.spec.pos = pos;
                if let Some(tr) = m.target_rot {
                    obj.spec.rot = lerp_vec3(m.start_rot, tr, t);
                }
                let radius = obj.spec.stream_distance.max(0.0);
                self.object_grid.update(id, pos.x, pos.y, radius);
            }
        }

        finished
    }

    fn sync_attached_objects(&mut self) {
        if self.attached_objects.is_empty() {
            return;
        }

        self.scratch_attached.clear();
        self.scratch_attached
            .extend(self.attached_objects.iter().copied());

        // Pass 1: Sync objects attached to vehicles or players (and auto-detach missing parents).
        for idx in 0..self.scratch_attached.len() {
            let id = self.scratch_attached[idx];
            let Some(attachment) = self.objects.get(id).and_then(|o| o.attachment) else {
                self.attached_objects.remove(&id);
                continue;
            };
            let new_pos = match attachment {
                AttachmentTarget::Vehicle { vehicle_id, .. } => {
                    self.backend.vehicle_pos(vehicle_id)
                }
                AttachmentTarget::Player { player_id, .. } => self.backend.player_pos(player_id),
                AttachmentTarget::DynamicObject { .. } => continue,
            };

            let Some(obj) = self.objects.get_mut(id) else {
                self.attached_objects.remove(&id);
                continue;
            };
            match new_pos {
                Some(pos) => {
                    obj.spec.pos = pos;
                    let radius = obj.spec.stream_distance.max(0.0);
                    self.object_grid.update(id, pos.x, pos.y, radius);
                }
                None => {
                    obj.attachment = None;
                    obj.recreate_rev = obj.recreate_rev.wrapping_add(1);
                    self.attached_objects.remove(&id);
                }
            }
        }

        // Pass 2: Propagate positions along DynamicObject -> DynamicObject attachment chains.
        let max_passes = self.scratch_attached.len().min(8);
        for _ in 0..max_passes {
            let mut changed = false;
            for idx in 0..self.scratch_attached.len() {
                let id = self.scratch_attached[idx];
                let Some(AttachmentTarget::DynamicObject { parent_id, .. }) =
                    self.objects.get(id).and_then(|o| o.attachment)
                else {
                    continue;
                };
                let Some(parent_pos) = self.objects.get(parent_id).map(|p| p.spec.pos) else {
                    if let Some(obj) = self.objects.get_mut(id) {
                        obj.attachment = None;
                        obj.recreate_rev = obj.recreate_rev.wrapping_add(1);
                    }
                    self.attached_objects.remove(&id);
                    continue;
                };
                if let Some(obj) = self.objects.get_mut(id) {
                    if obj.spec.pos != parent_pos {
                        obj.spec.pos = parent_pos;
                        let radius = obj.spec.stream_distance.max(0.0);
                        self.object_grid
                            .update(id, parent_pos.x, parent_pos.y, radius);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn sync_attached_areas(&mut self) {
        if self.attached_areas.is_empty() {
            return;
        }

        self.scratch_area_ids.clear();
        self.scratch_area_ids
            .extend(self.attached_areas.iter().copied());

        for idx in 0..self.scratch_area_ids.len() {
            let id = self.scratch_area_ids[idx];
            let Some(attachment) = self.areas.get(id).and_then(|a| a.attachment) else {
                self.attached_areas.remove(&id);
                continue;
            };
            let new_anchor = match attachment {
                AttachmentTarget::Vehicle {
                    vehicle_id, offset, ..
                } => self.backend.vehicle_pos(vehicle_id).map(|p| p + offset),
                AttachmentTarget::Player {
                    player_id, offset, ..
                } => self.backend.player_pos(player_id).map(|p| p + offset),
                AttachmentTarget::DynamicObject {
                    parent_id, offset, ..
                } => self.objects.get(parent_id).map(|o| o.spec.pos + offset),
            };

            let Some(area) = self.areas.get_mut(id) else {
                self.attached_areas.remove(&id);
                continue;
            };

            match new_anchor {
                Some(anchor) => {
                    if let Some(base) = &area.base_shape {
                        area.spec.shape = base.reanchored_at(anchor);
                        let (min_x, min_y, max_x, max_y) = area.spec.shape.aabb_2d();
                        self.area_grid.update(id, min_x, min_y, max_x, max_y);
                    }
                }
                None => {
                    area.attachment = None;
                    area.base_shape = None;
                    self.attached_areas.remove(&id);
                }
            }
        }
    }

    fn sync_attached_text_labels(&mut self) {
        if self.attached_text_labels.is_empty() {
            return;
        }

        self.scratch_label_ids.clear();
        self.scratch_label_ids
            .extend(self.attached_text_labels.iter().copied());

        for idx in 0..self.scratch_label_ids.len() {
            let id = self.scratch_label_ids[idx];
            let Some(attachment) = self.text_labels.get(id).and_then(|l| l.spec.attachment) else {
                self.attached_text_labels.remove(&id);
                continue;
            };
            let new_pos = match attachment {
                TextLabelAttachment::Player(pid) => self.backend.player_pos(pid),
                TextLabelAttachment::Vehicle(vid) => self.backend.vehicle_pos(vid),
            };
            let Some(label) = self.text_labels.get_mut(id) else {
                self.attached_text_labels.remove(&id);
                continue;
            };
            match new_pos {
                Some(pos) => {
                    if label.world_pos != pos {
                        label.world_pos = pos;
                        let radius = label.spec.stream_distance.max(0.0);
                        self.text_label_grid.update(id, pos.x, pos.y, radius);
                    }
                }
                None => {
                    label.spec.attachment = None;
                    label.recreate_rev = label.recreate_rev.wrapping_add(1);
                    self.attached_text_labels.remove(&id);
                }
            }
        }
    }

    /// Forces an immediate streaming pass for `player_id` (e.g. after teleporting).
    pub fn update_player(&mut self, player_id: i32, handle: B::PlayerHandle, now: Instant) {
        self.on_player_connect(player_id, handle);
        self.run_player_update(player_id, now, None);
        self.update_global_pools(now, None);
    }

    /// Forces an immediate streaming pass for `player_id` using an explicit coordinate/world/interior
    /// override (`Streamer_UpdateEx` equivalent).
    pub fn update_player_at_pos(
        &mut self,
        player_id: i32,
        handle: B::PlayerHandle,
        pos: Vector3,
        world: Option<i32>,
        interior: Option<i32>,
        now: Instant,
    ) {
        self.on_player_connect(player_id, handle);
        let base = self.backend.player_context(handle);
        let ctx = PlayerContext {
            id: player_id,
            pos,
            world: world.unwrap_or(base.world),
            interior: interior.unwrap_or(base.interior),
        };
        self.run_player_update(player_id, now, Some(ctx));
        self.update_global_pools(now, Some(ctx));
    }

    fn run_player_update(
        &mut self,
        player_id: i32,
        now: Instant,
        ctx_override: Option<PlayerContext>,
    ) {
        let Some(p_ref) = self.players.get(&player_id) else {
            return;
        };
        let handle = p_ref.handle;
        let ctx = ctx_override.unwrap_or_else(|| self.backend.player_context(handle));

        self.scratch_candidates.clear();
        self.object_grid
            .query_point(ctx.pos.x, ctx.pos.y, &mut self.scratch_candidates);

        self.scratch_ranked.clear();
        let p_check = &self.players[&player_id];
        for &id in &self.scratch_candidates {
            if !p_check.is_item_enabled(ItemType::Object as u8, id.raw_bits()) {
                continue;
            }
            let Some(obj) = self.objects.get(id) else {
                continue;
            };
            let spec = &obj.spec;
            if spec.stream_distance <= 0.0
                || !spec.worlds.matches(&ctx.world)
                || !spec.interiors.matches(&ctx.interior)
                || !spec.players.matches(&ctx.id)
            {
                continue;
            }

            let dx = spec.pos.x - ctx.pos.x;
            let dy = spec.pos.y - ctx.pos.y;
            let dz = spec.pos.z - ctx.pos.z;
            let dist_sq = dx * dx + dy * dy + dz * dz;
            if dist_sq <= spec.stream_distance * spec.stream_distance {
                self.scratch_ranked.push(RankedCandidate {
                    id,
                    priority: spec.priority,
                    dist_sq,
                });
            }
        }

        let cap = self.config.max_objects_per_player;
        if self.scratch_ranked.len() > cap {
            if cap == 0 {
                self.scratch_ranked.clear();
            } else {
                self.scratch_ranked.select_nth_unstable_by(cap - 1, |a, b| {
                    b.priority
                        .cmp(&a.priority)
                        .then_with(|| a.dist_sq.total_cmp(&b.dist_sq))
                });
                self.scratch_ranked.truncate(cap);
            }
        }

        self.scratch_desired.clear();
        self.scratch_desired
            .extend(self.scratch_ranked.iter().map(|c| c.id));

        let pstate = self
            .players
            .get_mut(&player_id)
            .expect("player checked above");
        pstate.last_update = Some(now);

        // Identify items to destroy first (out of range or needing full recreation).
        self.scratch_to_destroy.clear();
        for (&id, active) in &pstate.active_objects {
            if !self.scratch_desired.contains(&id) {
                self.scratch_to_destroy.push(id);
                continue;
            }
            if let Some(obj) = self.objects.get(id) {
                if obj.recreate_rev != active.recreate_rev {
                    self.scratch_to_destroy.push(id);
                }
            }
        }

        // Phase 1: Destroy out-of-range / invalidated objects first to free engine slots.
        for &id in &self.scratch_to_destroy {
            if let Some(active) = pstate.active_objects.remove(&id) {
                pstate.engine_to_object.remove(&active.engine_key);
                self.backend
                    .destroy_player_object(pstate.handle, active.engine_obj);
            }
        }

        // Phase 2: Update transforms on kept objects and create newly in-range objects.
        self.scratch_deferred_attach.clear();
        for candidate in &self.scratch_ranked {
            let id = candidate.id;
            let Some(obj) = self.objects.get(id) else {
                continue;
            };

            if let Some(active) = pstate.active_objects.get_mut(&id) {
                if obj.transform_rev != active.transform_rev {
                    self.backend.update_player_object_transform(
                        &active.engine_obj,
                        obj.spec.pos,
                        obj.spec.rot,
                    );
                    active.transform_rev = obj.transform_rev;
                }
                continue;
            }

            if pstate.active_objects.len() >= cap {
                break;
            }

            if matches!(obj.attachment, Some(AttachmentTarget::DynamicObject { .. })) {
                self.scratch_deferred_attach.push(id);
                continue;
            }

            spawn_object_for_player(&mut self.backend, pstate, id, obj);
        }

        // Phase 2b: Create objects attached to other DynamicObjects once their parents exist.
        while !self.scratch_deferred_attach.is_empty() && pstate.active_objects.len() < cap {
            let mut progressed = false;
            let mut idx = 0;
            while idx < self.scratch_deferred_attach.len() && pstate.active_objects.len() < cap {
                let id = self.scratch_deferred_attach[idx];
                let Some(obj) = self.objects.get(id) else {
                    self.scratch_deferred_attach.swap_remove(idx);
                    continue;
                };
                let Some(AttachmentTarget::DynamicObject { parent_id, .. }) = obj.attachment else {
                    self.scratch_deferred_attach.swap_remove(idx);
                    continue;
                };
                if !pstate.active_objects.contains_key(&parent_id) {
                    idx += 1;
                    continue;
                }

                spawn_object_for_player(&mut self.backend, pstate, id, obj);
                self.scratch_deferred_attach.swap_remove(idx);
                progressed = true;
            }
            if !progressed {
                break;
            }
        }

        // Phase 3: Evaluate dynamic areas and record leave/enter transitions.
        if !self.areas.is_empty() || !pstate.active_areas.is_empty() {
            self.scratch_area_candidates.clear();
            self.area_grid
                .query_point(ctx.pos.x, ctx.pos.y, &mut self.scratch_area_candidates);

            self.scratch_current_areas.clear();
            for &aid in &self.scratch_area_candidates {
                if !pstate.is_item_enabled(ItemType::Area as u8, aid.raw_bits()) {
                    continue;
                }
                let Some(area) = self.areas.get(aid) else {
                    continue;
                };
                if area.spec.worlds.matches(&ctx.world)
                    && area.spec.interiors.matches(&ctx.interior)
                    && area.spec.players.matches(&ctx.id)
                    && area.spec.shape.contains(ctx.pos)
                {
                    self.scratch_current_areas.insert(aid);
                }
            }

            let mut left: Vec<DynamicAreaId> = pstate
                .active_areas
                .iter()
                .copied()
                .filter(|id| !self.scratch_current_areas.contains(id))
                .collect();
            let mut entered: Vec<DynamicAreaId> = self
                .scratch_current_areas
                .iter()
                .copied()
                .filter(|id| !pstate.active_areas.contains(id))
                .collect();

            let by_priority_desc = |a: &DynamicAreaId, b: &DynamicAreaId| {
                let pa = self.areas.get(*a).map_or(0, |x| x.spec.priority);
                let pb = self.areas.get(*b).map_or(0, |x| x.spec.priority);
                pb.cmp(&pa)
            };
            left.sort_by(by_priority_desc);
            entered.sort_by(by_priority_desc);

            let player_handle = pstate.handle;
            for area in left {
                self.pending_area_events.push(AreaTransition::Leave {
                    player: player_handle,
                    area,
                });
            }
            for area in entered {
                self.pending_area_events.push(AreaTransition::Enter {
                    player: player_handle,
                    area,
                });
            }

            std::mem::swap(&mut pstate.active_areas, &mut self.scratch_current_areas);
        }

        // Phase 4: Stream 3D text labels, map icons, checkpoints, and race checkpoints.
        self.update_text_labels_for_player(player_id, &ctx);
        self.update_map_icons_for_player(player_id, &ctx);
        self.update_checkpoint_for_player(player_id, &ctx);
        self.update_race_checkpoint_for_player(player_id, &ctx);
    }

    fn update_text_labels_for_player(&mut self, player_id: i32, ctx: &PlayerContext) {
        if self.text_labels.is_empty()
            && self
                .players
                .get(&player_id)
                .is_none_or(|p| p.active_text_labels.is_empty())
        {
            return;
        }
        let Some(pstate) = self.players.get(&player_id) else {
            return;
        };
        let ranked = rank_point_pool(
            &self.text_labels,
            &self.text_label_grid,
            ctx,
            self.config.max_text_labels_per_player,
            |id| pstate.is_item_enabled(ItemType::TextLabel as u8, id.raw_bits()),
            |l| {
                (
                    l.world_pos,
                    l.spec.stream_distance,
                    l.spec.priority,
                    &l.spec.worlds,
                    &l.spec.interiors,
                    &l.spec.players,
                )
            },
        );
        let desired: HashSet<DynamicTextLabelId> = ranked.iter().map(|c| c.id).collect();
        let Some(pstate) = self.players.get_mut(&player_id) else {
            return;
        };

        let to_destroy: Vec<DynamicTextLabelId> = pstate
            .active_text_labels
            .iter()
            .filter_map(|(&id, active)| {
                if !desired.contains(&id) {
                    return Some(id);
                }
                self.text_labels
                    .get(id)
                    .is_some_and(|l| l.recreate_rev != active.recreate_rev)
                    .then_some(id)
            })
            .collect();

        for id in to_destroy {
            if let Some(active) = pstate.active_text_labels.remove(&id) {
                self.backend
                    .destroy_player_text_label(pstate.handle, active.engine_label);
            }
        }

        for c in ranked {
            let Some(label) = self.text_labels.get(c.id) else {
                continue;
            };
            if let Some(active) = pstate.active_text_labels.get_mut(&c.id) {
                if label.text_rev != active.text_rev {
                    self.backend.update_player_text_label(
                        &active.engine_label,
                        label.spec.colour,
                        &label.spec.text,
                    );
                    active.text_rev = label.text_rev;
                }
                continue;
            }
            if pstate.active_text_labels.len() >= self.config.max_text_labels_per_player {
                break;
            }
            if let Some(engine_label) = self
                .backend
                .create_player_text_label(pstate.handle, &label.spec)
            {
                pstate.active_text_labels.insert(
                    c.id,
                    ActiveTextLabel {
                        engine_label,
                        text_rev: label.text_rev,
                        recreate_rev: label.recreate_rev,
                    },
                );
            }
        }
    }

    fn update_map_icons_for_player(&mut self, player_id: i32, ctx: &PlayerContext) {
        if self.map_icons.is_empty()
            && self
                .players
                .get(&player_id)
                .is_none_or(|p| p.active_map_icons.is_empty())
        {
            return;
        }
        let cap = self
            .config
            .max_map_icons_per_player
            .min(MAX_PLAYER_MAP_ICON_SLOTS);
        let Some(pstate) = self.players.get(&player_id) else {
            return;
        };
        let ranked = rank_point_pool(
            &self.map_icons,
            &self.map_icon_grid,
            ctx,
            cap,
            |id| pstate.is_item_enabled(ItemType::MapIcon as u8, id.raw_bits()),
            |i| {
                (
                    i.spec.pos,
                    i.spec.stream_distance,
                    i.spec.priority,
                    &i.spec.worlds,
                    &i.spec.interiors,
                    &i.spec.players,
                )
            },
        );
        let desired: HashSet<DynamicMapIconId> = ranked.iter().map(|c| c.id).collect();
        let Some(pstate) = self.players.get_mut(&player_id) else {
            return;
        };

        let to_remove: Vec<DynamicMapIconId> = pstate
            .active_map_icons
            .keys()
            .copied()
            .filter(|id| !desired.contains(id))
            .collect();
        for id in to_remove {
            if let Some(active) = pstate.active_map_icons.remove(&id) {
                self.backend
                    .remove_player_map_icon(pstate.handle, active.slot);
                pstate.free_map_icon_slots.push(active.slot);
            }
        }

        for c in ranked {
            let Some(icon) = self.map_icons.get(c.id) else {
                continue;
            };
            if let Some(active) = pstate.active_map_icons.get_mut(&c.id) {
                if icon.rev != active.rev {
                    self.backend
                        .set_player_map_icon(pstate.handle, active.slot, &icon.spec);
                    active.rev = icon.rev;
                }
                continue;
            }
            if let Some(slot) = pstate.free_map_icon_slots.pop() {
                if self
                    .backend
                    .set_player_map_icon(pstate.handle, slot, &icon.spec)
                {
                    pstate.active_map_icons.insert(
                        c.id,
                        ActiveMapIcon {
                            slot,
                            rev: icon.rev,
                        },
                    );
                } else {
                    pstate.free_map_icon_slots.push(slot);
                }
            }
        }
    }

    fn update_checkpoint_for_player(&mut self, player_id: i32, ctx: &PlayerContext) {
        if self.checkpoints.is_empty()
            && self
                .players
                .get(&player_id)
                .is_none_or(|p| p.active_checkpoint.is_none())
        {
            return;
        }
        let Some(pstate) = self.players.get(&player_id) else {
            return;
        };
        let best = rank_point_pool(
            &self.checkpoints,
            &self.checkpoint_grid,
            ctx,
            1,
            |id| pstate.is_item_enabled(ItemType::Checkpoint as u8, id.raw_bits()),
            |cp| {
                (
                    cp.spec.pos,
                    cp.spec.stream_distance,
                    cp.spec.priority,
                    &cp.spec.worlds,
                    &cp.spec.interiors,
                    &cp.spec.players,
                )
            },
        )
        .into_iter()
        .next()
        .map(|c| c.id);

        let Some(pstate) = self.players.get_mut(&player_id) else {
            return;
        };
        match best {
            None => {
                if pstate.active_checkpoint.take().is_some() {
                    pstate.in_checkpoint = false;
                    self.backend.disable_player_checkpoint(pstate.handle);
                }
            }
            Some(id) => {
                let Some(cp) = self.checkpoints.get(id) else {
                    return;
                };
                let unchanged = matches!(
                    pstate.active_checkpoint,
                    Some((cur_id, cur_rev)) if cur_id == id && cur_rev == cp.rev
                );
                if !unchanged {
                    pstate.in_checkpoint = false;
                    if self.backend.set_player_checkpoint(pstate.handle, &cp.spec) {
                        pstate.active_checkpoint = Some((id, cp.rev));
                    }
                }
            }
        }
    }

    fn update_race_checkpoint_for_player(&mut self, player_id: i32, ctx: &PlayerContext) {
        if self.race_checkpoints.is_empty()
            && self
                .players
                .get(&player_id)
                .is_none_or(|p| p.active_race_checkpoint.is_none())
        {
            return;
        }
        let Some(pstate) = self.players.get(&player_id) else {
            return;
        };
        let best = rank_point_pool(
            &self.race_checkpoints,
            &self.race_checkpoint_grid,
            ctx,
            1,
            |id| pstate.is_item_enabled(ItemType::RaceCheckpoint as u8, id.raw_bits()),
            |cp| {
                (
                    cp.spec.pos,
                    cp.spec.stream_distance,
                    cp.spec.priority,
                    &cp.spec.worlds,
                    &cp.spec.interiors,
                    &cp.spec.players,
                )
            },
        )
        .into_iter()
        .next()
        .map(|c| c.id);

        let Some(pstate) = self.players.get_mut(&player_id) else {
            return;
        };
        match best {
            None => {
                if pstate.active_race_checkpoint.take().is_some() {
                    pstate.in_race_checkpoint = false;
                    self.backend.disable_player_race_checkpoint(pstate.handle);
                }
            }
            Some(id) => {
                let Some(cp) = self.race_checkpoints.get(id) else {
                    return;
                };
                let unchanged = matches!(
                    pstate.active_race_checkpoint,
                    Some((cur_id, cur_rev)) if cur_id == id && cur_rev == cp.rev
                );
                if !unchanged {
                    pstate.in_race_checkpoint = false;
                    if self
                        .backend
                        .set_player_race_checkpoint(pstate.handle, &cp.spec)
                    {
                        pstate.active_race_checkpoint = Some((id, cp.rev));
                    }
                }
            }
        }
    }

    fn update_global_pools(&mut self, now: Instant, ctx_override: Option<PlayerContext>) {
        self.last_global_update = Some(now);
        if self.pickups.is_empty()
            && self.active_pickups.is_empty()
            && self.actors.is_empty()
            && self.active_actors.is_empty()
        {
            return;
        }

        let contexts: Vec<(PlayerContext, B::PlayerHandle)> = self
            .players
            .iter()
            .map(|(&pid, p)| {
                let ctx = match ctx_override {
                    Some(ov) if ov.id == pid => ov,
                    _ => self.backend.player_context(p.handle),
                };
                (ctx, p.handle)
            })
            .collect();

        self.update_global_pickups(&contexts);
        self.update_global_actors(&contexts);
    }

    fn update_global_pickups(&mut self, contexts: &[(PlayerContext, B::PlayerHandle)]) {
        if self.pickups.is_empty() && self.active_pickups.is_empty() {
            return;
        }

        let any_pickup_toggles = self
            .players
            .values()
            .any(|p| p.has_toggles_for(ItemType::Pickup as u8));

        let ranked = rank_global_pool(
            &self.pickups,
            &self.pickup_grid,
            contexts,
            self.config.max_pickups,
            |pid, id| {
                self.players
                    .get(&pid)
                    .is_none_or(|p| p.is_item_enabled(ItemType::Pickup as u8, id.raw_bits()))
            },
            |p| {
                (
                    p.spec.pos,
                    p.spec.stream_distance,
                    p.spec.priority,
                    &p.spec.worlds,
                    &p.spec.interiors,
                    &p.spec.players,
                )
            },
        );
        let desired: HashSet<DynamicPickupId> = ranked.iter().map(|c| c.id).collect();

        let to_destroy: Vec<DynamicPickupId> = self
            .active_pickups
            .iter()
            .filter_map(|(&id, active)| {
                if !desired.contains(&id) {
                    return Some(id);
                }
                self.pickups
                    .get(id)
                    .is_some_and(|p| p.recreate_rev != active.recreate_rev)
                    .then_some(id)
            })
            .collect();

        for id in to_destroy {
            if let Some(active) = self.active_pickups.remove(&id) {
                self.engine_to_pickup.remove(&active.engine_key);
                self.backend.destroy_pickup(active.handle);
            }
        }

        for c in ranked {
            let Some(p) = self.pickups.get(c.id) else {
                continue;
            };
            if !self.active_pickups.contains_key(&c.id) {
                if self.active_pickups.len() >= self.config.max_pickups {
                    break;
                }
                if let Some((handle, engine_key)) = self.backend.create_pickup(&p.spec) {
                    self.engine_to_pickup.insert(engine_key, c.id);
                    self.active_pickups.insert(
                        c.id,
                        ActivePickup {
                            handle,
                            engine_key,
                            recreate_rev: p.recreate_rev,
                            hidden_for: HashSet::new(),
                        },
                    );
                }
            }

            // Sync per-player visibility when interior/player/multi-world filters or toggles are used.
            let needs_per_player_visibility =
                !matches!(p.spec.worlds, Filter::All | Filter::Single(_))
                    || !p.spec.interiors.is_all()
                    || !p.spec.players.is_all()
                    || any_pickup_toggles;
            if needs_per_player_visibility {
                if let Some(active) = self.active_pickups.get_mut(&c.id) {
                    for &(ref ctx, phandle) in contexts {
                        let toggled_on = self.players.get(&ctx.id).is_none_or(|ps| {
                            ps.is_item_enabled(ItemType::Pickup as u8, c.id.raw_bits())
                        });
                        let visible = toggled_on
                            && p.spec.worlds.matches(&ctx.world)
                            && p.spec.interiors.matches(&ctx.interior)
                            && p.spec.players.matches(&ctx.id);
                        if !visible && active.hidden_for.insert(ctx.id) {
                            self.backend.set_pickup_visible_for_player(
                                &active.handle,
                                phandle,
                                false,
                            );
                        } else if visible && active.hidden_for.remove(&ctx.id) {
                            self.backend.set_pickup_visible_for_player(
                                &active.handle,
                                phandle,
                                true,
                            );
                        }
                    }
                }
            } else if let Some(active) = self.active_pickups.get_mut(&c.id) {
                if !active.hidden_for.is_empty() {
                    let to_show: Vec<i32> = active.hidden_for.drain().collect();
                    for pid in to_show {
                        if let Some(pstate) = self.players.get(&pid) {
                            self.backend.set_pickup_visible_for_player(
                                &active.handle,
                                pstate.handle,
                                true,
                            );
                        }
                    }
                }
            }
        }
    }

    fn update_global_actors(&mut self, contexts: &[(PlayerContext, B::PlayerHandle)]) {
        if self.actors.is_empty() && self.active_actors.is_empty() {
            return;
        }

        let ranked = rank_global_pool(
            &self.actors,
            &self.actor_grid,
            contexts,
            self.config.max_actors,
            |pid, id| {
                self.players
                    .get(&pid)
                    .is_none_or(|p| p.is_item_enabled(ItemType::Actor as u8, id.raw_bits()))
            },
            |a| {
                (
                    a.spec.pos,
                    a.spec.stream_distance,
                    a.spec.priority,
                    &a.spec.worlds,
                    &a.spec.interiors,
                    &a.spec.players,
                )
            },
        );
        let desired: HashSet<DynamicActorId> = ranked.iter().map(|c| c.id).collect();

        let to_destroy: Vec<DynamicActorId> = self
            .active_actors
            .iter()
            .filter_map(|(&id, active)| {
                if !desired.contains(&id) {
                    return Some(id);
                }
                self.actors
                    .get(id)
                    .is_some_and(|a| a.recreate_rev != active.recreate_rev)
                    .then_some(id)
            })
            .collect();

        for id in to_destroy {
            if let Some(active) = self.active_actors.remove(&id) {
                self.engine_to_actor.remove(&active.engine_key);
                self.backend.destroy_actor(active.handle);
            }
        }

        for c in ranked {
            let Some(a) = self.actors.get(c.id) else {
                continue;
            };
            if let Some(active) = self.active_actors.get_mut(&c.id) {
                if a.anim_rev != active.anim_rev {
                    self.backend
                        .apply_actor_animation(&active.handle, a.spec.animation.as_ref());
                    active.anim_rev = a.anim_rev;
                }
                continue;
            }
            if self.active_actors.len() >= self.config.max_actors {
                break;
            }
            if let Some((handle, engine_key)) = self.backend.create_actor(&a.spec) {
                self.engine_to_actor.insert(engine_key, c.id);
                self.active_actors.insert(
                    c.id,
                    ActiveActor {
                        handle,
                        engine_key,
                        recreate_rev: a.recreate_rev,
                        anim_rev: a.anim_rev,
                    },
                );
            }
        }
    }
}

fn rank_global_pool<Tag, T, P: Copy, E, F>(
    arena: &Arena<Tag, T>,
    grid: &SpatialGrid2D<Handle<Tag>>,
    contexts: &[(PlayerContext, P)],
    cap: usize,
    is_enabled: E,
    extract: F,
) -> Vec<RankedCandidate<Handle<Tag>>>
where
    E: Fn(i32, Handle<Tag>) -> bool,
    F: Fn(&T) -> (Vector3, f32, i32, &Filter<i32>, &Filter<i32>, &Filter<i32>),
{
    if cap == 0 || arena.is_empty() || contexts.is_empty() {
        return Vec::new();
    }

    let mut candidates = Vec::new();
    let mut best_by_id: HashMap<Handle<Tag>, (i32, f32)> = HashMap::new();

    for (ctx, _) in contexts {
        candidates.clear();
        grid.query_point(ctx.pos.x, ctx.pos.y, &mut candidates);
        for &id in &candidates {
            if !is_enabled(ctx.id, id) {
                continue;
            }
            let Some(item) = arena.get(id) else {
                continue;
            };
            let (pos, stream_distance, priority, worlds, interiors, players) = extract(item);
            if stream_distance <= 0.0
                || !worlds.matches(&ctx.world)
                || !interiors.matches(&ctx.interior)
                || !players.matches(&ctx.id)
            {
                continue;
            }
            let dx = pos.x - ctx.pos.x;
            let dy = pos.y - ctx.pos.y;
            let dz = pos.z - ctx.pos.z;
            let dist_sq = dx * dx + dy * dy + dz * dz;
            if dist_sq <= stream_distance * stream_distance {
                best_by_id
                    .entry(id)
                    .and_modify(|(_, min_d)| {
                        if dist_sq < *min_d {
                            *min_d = dist_sq;
                        }
                    })
                    .or_insert((priority, dist_sq));
            }
        }
    }

    let mut ranked: Vec<RankedCandidate<Handle<Tag>>> = best_by_id
        .into_iter()
        .map(|(id, (priority, dist_sq))| RankedCandidate {
            id,
            priority,
            dist_sq,
        })
        .collect();

    if ranked.len() > cap {
        ranked.select_nth_unstable_by(cap - 1, |a, b| {
            b.priority
                .cmp(&a.priority)
                .then_with(|| a.dist_sq.total_cmp(&b.dist_sq))
        });
        ranked.truncate(cap);
    }
    ranked
}

fn rank_point_pool<Tag, T, E, F>(
    arena: &Arena<Tag, T>,
    grid: &SpatialGrid2D<Handle<Tag>>,
    ctx: &PlayerContext,
    cap: usize,
    is_enabled: E,
    extract: F,
) -> Vec<RankedCandidate<Handle<Tag>>>
where
    E: Fn(Handle<Tag>) -> bool,
    F: Fn(&T) -> (Vector3, f32, i32, &Filter<i32>, &Filter<i32>, &Filter<i32>),
{
    if cap == 0 || arena.is_empty() {
        return Vec::new();
    }
    let mut candidates = Vec::new();
    grid.query_point(ctx.pos.x, ctx.pos.y, &mut candidates);

    let mut ranked = Vec::new();
    for id in candidates {
        if !is_enabled(id) {
            continue;
        }
        let Some(item) = arena.get(id) else {
            continue;
        };
        let (pos, stream_distance, priority, worlds, interiors, players) = extract(item);
        if stream_distance <= 0.0
            || !worlds.matches(&ctx.world)
            || !interiors.matches(&ctx.interior)
            || !players.matches(&ctx.id)
        {
            continue;
        }
        let dx = pos.x - ctx.pos.x;
        let dy = pos.y - ctx.pos.y;
        let dz = pos.z - ctx.pos.z;
        let dist_sq = dx * dx + dy * dy + dz * dz;
        if dist_sq <= stream_distance * stream_distance {
            ranked.push(RankedCandidate {
                id,
                priority,
                dist_sq,
            });
        }
    }

    if ranked.len() > cap {
        ranked.select_nth_unstable_by(cap - 1, |a, b| {
            b.priority
                .cmp(&a.priority)
                .then_with(|| a.dist_sq.total_cmp(&b.dist_sq))
        });
        ranked.truncate(cap);
    }
    ranked
}

#[inline]
fn spawn_object_for_player<B: StreamBackend>(
    backend: &mut B,
    pstate: &mut PlayerStreamState<B::PlayerHandle, B::ObjectHandle, B::TextLabelHandle>,
    id: DynamicObjectId,
    obj: &DynamicObject,
) {
    let Some((engine_obj, engine_key)) = backend.create_player_object(pstate.handle, &obj.spec)
    else {
        return;
    };

    if obj.spec.no_camera_collision {
        backend.set_player_object_no_camera_collision(&engine_obj);
    }
    for (mat_idx, mat) in &obj.materials {
        backend.set_player_object_material(&engine_obj, *mat_idx, mat);
    }
    if let Some(target) = obj.attachment {
        apply_attachment(backend, pstate, &engine_obj, target);
    }
    if let Some(m) = obj.move_state {
        backend.move_player_object(
            &engine_obj,
            m.target_pos,
            m.speed,
            m.target_rot.unwrap_or(NO_ROT_CHANGE),
        );
    }
    pstate.active_objects.insert(
        id,
        ActiveObject {
            engine_obj,
            engine_key,
            transform_rev: obj.transform_rev,
            recreate_rev: obj.recreate_rev,
        },
    );
    pstate.engine_to_object.insert(engine_key, id);
}

#[inline]
fn apply_attachment<B: StreamBackend>(
    backend: &mut B,
    pstate: &PlayerStreamState<B::PlayerHandle, B::ObjectHandle, B::TextLabelHandle>,
    engine_obj: &B::ObjectHandle,
    target: AttachmentTarget,
) {
    match target {
        AttachmentTarget::Vehicle {
            vehicle_id,
            offset,
            rot,
        } => {
            backend.attach_player_object_to_vehicle(engine_obj, vehicle_id, offset, rot);
        }
        AttachmentTarget::Player {
            player_id,
            offset,
            rot,
        } => {
            backend.attach_player_object_to_player(engine_obj, player_id, offset, rot);
        }
        AttachmentTarget::DynamicObject {
            parent_id,
            offset,
            rot,
        } => {
            if let Some(parent_active) = pstate.active_objects.get(&parent_id) {
                backend.attach_player_object_to_object(
                    engine_obj,
                    &parent_active.engine_obj,
                    offset,
                    rot,
                );
            }
        }
    }
}

#[inline]
fn lerp_vec3(a: Vector3, b: Vector3, t: f32) -> Vector3 {
    Vector3::new(
        a.x + (b.x - a.x) * t,
        a.y + (b.y - a.y) * t,
        a.z + (b.z - a.z) * t,
    )
}
