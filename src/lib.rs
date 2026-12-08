//! Native Rust streamer crate for `open.mp` (`omprs`) gamemodes.
//!
//! Provides spatial indexing, per-player slot budgeting, and Incognito-style lifecycle/callbacks
//! for dynamic objects, areas, 3D text labels, map icons, checkpoints, race checkpoints, pickups,
//! and actors.
//!
//! # Quick Start
//! ```no_run
//! use omp::{events::Events, main, register, types::vector::Vector3};
//! use omp_streamer::{DynamicObjectId, DynamicObjectSpec, Streamer, StreamerEvents};
//!
//! struct GameMode {
//!     streamer: Option<Streamer>,
//! }
//!
//! impl Events for GameMode {}
//!
//! impl StreamerEvents for GameMode {
//!     fn on_dynamic_object_moved(&mut self, _object: DynamicObjectId) {}
//! }
//!
//! #[main]
//! pub fn game_main() {
//!     let gm = register!(GameMode { streamer: None });
//!     let streamer = Streamer::init(&gm);
//!     streamer.create_dynamic_object(
//!         DynamicObjectSpec::new(1337, Vector3::new(0.0, 0.0, 3.0), Vector3::default())
//!             .stream_distance(250.0),
//!     );
//!     gm.borrow_mut().streamer = Some(streamer);
//! }
//! ```

#![warn(missing_docs)]

mod arena;
mod dynamic_area;
mod engine;
mod events;
mod extra;
mod filter;
mod items;
mod object;
mod omp_backend;
mod runner;
mod spatial;

#[cfg(test)]
mod tests;

use std::cell::RefCell;
use std::rc::{Rc, Weak};
use std::time::{Duration, Instant};

use omp::objects::{ObjectMaterialSize, ObjectMaterialTextAlign};
use omp::players::Player;
use omp::types::animationdata::AnimationData;
use omp::types::colour::Colour;
use omp::types::vector::Vector3;
use omp::vehicles::Vehicle;

use crate::engine::StreamerCore;
use crate::omp_backend::OmpBackend;
use crate::runner::StreamerRunner;

pub use crate::arena::Handle;
pub use crate::dynamic_area::{AreaShape, AreaTag, DynamicAreaId, DynamicAreaSpec};
pub use crate::engine::StreamerConfig;
pub use crate::events::StreamerEvents;
pub use crate::extra::{ItemType, StreamerItemId};
pub use crate::filter::Filter;
pub use crate::items::{
    ActorTag, CheckpointTag, DynamicActorId, DynamicActorSpec, DynamicCheckpointId,
    DynamicCheckpointSpec, DynamicMapIconId, DynamicMapIconSpec, DynamicPickupId,
    DynamicPickupSpec, DynamicRaceCheckpointId, DynamicRaceCheckpointSpec, DynamicTextLabelId,
    DynamicTextLabelSpec, MapIconTag, PickupTag, RaceCheckpointTag, TextLabelAttachment,
    TextLabelTag, MAX_PLAYER_MAP_ICON_SLOTS,
};
pub use crate::object::{
    AttachmentTarget, DynamicObjectId, DynamicObjectSpec, ObjectMaterial, ObjectTag,
    MAX_MATERIAL_SLOTS,
};

#[derive(Clone, Copy)]
struct ExtraId(i32);

/// Builder for configuring and registering a [`Streamer`] with `omp::runtime`.
pub struct StreamerBuilder {
    config: StreamerConfig,
    listener: Option<Weak<RefCell<dyn StreamerEvents>>>,
}

impl Default for StreamerBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamerBuilder {
    /// Creates a new builder with [`StreamerConfig::default`] and no event listener.
    pub fn new() -> Self {
        Self {
            config: StreamerConfig::default(),
            listener: None,
        }
    }

    /// Overrides the streamer configuration.
    pub fn config(mut self, config: StreamerConfig) -> Self {
        self.config = config;
        self
    }

    /// Registers a listener via a weak reference derived from `listener` (avoids `Rc` cycles).
    pub fn listener<T: StreamerEvents + 'static>(mut self, listener: &Rc<RefCell<T>>) -> Self {
        let weak: Weak<RefCell<T>> = Rc::downgrade(listener);
        self.listener = Some(weak);
        self
    }

    /// Registers an existing `Weak` reference to a [`StreamerEvents`] listener.
    pub fn listener_weak<T: StreamerEvents + 'static>(
        mut self,
        listener: Weak<RefCell<T>>,
    ) -> Self {
        self.listener = Some(listener);
        self
    }

    /// Registers the streamer event module with `omp` and returns the public [`Streamer`] handle.
    pub fn build(self) -> Streamer {
        let core = Rc::new(RefCell::new(StreamerCore::new(self.config, OmpBackend)));
        omp::register!(StreamerRunner {
            core: Rc::clone(&core),
            listener: self.listener,
        });
        Streamer { core }
    }
}

/// Public handle to the open.mp streamer.
///
/// Cheap to clone; safe to invoke from inside [`StreamerEvents`] callbacks without `RefCell`
/// re-entrancy panics.
#[derive(Clone)]
pub struct Streamer {
    core: Rc<RefCell<StreamerCore<OmpBackend>>>,
}

impl Streamer {
    /// Initializes and registers the streamer with `omp`, forwarding events to `listener` via a weak reference.
    pub fn init<T: StreamerEvents + 'static>(listener: &Rc<RefCell<T>>) -> Self {
        StreamerBuilder::new().listener(listener).build()
    }

    /// Initializes and registers the streamer from an existing `Weak` reference to a listener.
    pub fn init_weak<T: StreamerEvents + 'static>(listener: Weak<RefCell<T>>) -> Self {
        StreamerBuilder::new().listener_weak(listener).build()
    }

    /// Initializes and registers the streamer with `omp` without an event listener.
    pub fn init_headless() -> Self {
        StreamerBuilder::new().build()
    }

    /// Returns a [`StreamerBuilder`] for custom configuration.
    pub fn builder() -> StreamerBuilder {
        StreamerBuilder::new()
    }

    // -------------------------------------------------------------------------
    // Dynamic Objects
    // -------------------------------------------------------------------------

    /// Creates a new dynamic object in the world pool.
    pub fn create_dynamic_object(&self, spec: DynamicObjectSpec) -> DynamicObjectId {
        self.core.borrow_mut().create_object(spec)
    }

    /// Destroys a dynamic object and removes it from all connected players.
    pub fn destroy_dynamic_object(&self, id: DynamicObjectId) -> bool {
        self.core.borrow_mut().destroy_object(id)
    }

    /// Returns `true` if `id` refers to an existing dynamic object.
    pub fn is_valid_dynamic_object(&self, id: DynamicObjectId) -> bool {
        self.core.borrow().is_valid_object(id)
    }

    /// Returns the total number of dynamic objects in the world pool.
    pub fn dynamic_object_count(&self) -> usize {
        self.core.borrow().object_count()
    }

    /// Returns the current world position of a dynamic object.
    pub fn get_dynamic_object_pos(&self, id: DynamicObjectId) -> Option<Vector3> {
        self.core.borrow().get_object_spec(id).map(|s| s.pos)
    }

    /// Returns the current Euler rotation of a dynamic object.
    pub fn get_dynamic_object_rot(&self, id: DynamicObjectId) -> Option<Vector3> {
        self.core.borrow().get_object_spec(id).map(|s| s.rot)
    }

    /// Returns the GTA model ID of a dynamic object.
    pub fn get_dynamic_object_model(&self, id: DynamicObjectId) -> Option<i32> {
        self.core.borrow().get_object_spec(id).map(|s| s.model_id)
    }

    /// Updates a dynamic object's position (cancelling any active movement).
    pub fn set_dynamic_object_pos(&self, id: DynamicObjectId, pos: Vector3) -> bool {
        self.core.borrow_mut().set_object_pos(id, pos)
    }

    /// Updates a dynamic object's rotation.
    pub fn set_dynamic_object_rot(&self, id: DynamicObjectId, rot: Vector3) -> bool {
        self.core.borrow_mut().set_object_rot(id, rot)
    }

    /// Changes a dynamic object's model ID (forces recreation for streaming players).
    pub fn set_dynamic_object_model(&self, id: DynamicObjectId, model_id: i32) -> bool {
        self.core.borrow_mut().set_object_model(id, model_id)
    }

    /// Updates the streaming radius of a dynamic object.
    pub fn set_dynamic_object_stream_distance(&self, id: DynamicObjectId, distance: f32) -> bool {
        self.core
            .borrow_mut()
            .set_object_stream_distance(id, distance)
    }

    /// Updates the virtual world filter of a dynamic object.
    pub fn set_dynamic_object_worlds(
        &self,
        id: DynamicObjectId,
        worlds: impl Into<Filter<i32>>,
    ) -> bool {
        self.core.borrow_mut().set_object_worlds(id, worlds.into())
    }

    /// Updates the interior filter of a dynamic object.
    pub fn set_dynamic_object_interiors(
        &self,
        id: DynamicObjectId,
        interiors: impl Into<Filter<i32>>,
    ) -> bool {
        self.core
            .borrow_mut()
            .set_object_interiors(id, interiors.into())
    }

    /// Updates the player filter of a dynamic object.
    pub fn set_dynamic_object_players(
        &self,
        id: DynamicObjectId,
        players: impl Into<Filter<i32>>,
    ) -> bool {
        self.core
            .borrow_mut()
            .set_object_players(id, players.into())
    }

    /// Updates the eviction priority of a dynamic object.
    pub fn set_dynamic_object_priority(&self, id: DynamicObjectId, priority: i32) -> bool {
        self.core.borrow_mut().set_object_priority(id, priority)
    }

    /// Moves a dynamic object toward `target_pos` at `speed` units/sec, optionally interpolating
    /// rotation toward `target_rot`. Returns the estimated travel duration, or `None` if invalid.
    pub fn move_dynamic_object(
        &self,
        id: DynamicObjectId,
        target_pos: Vector3,
        speed: f32,
        target_rot: Option<Vector3>,
    ) -> Option<Duration> {
        self.core
            .borrow_mut()
            .move_object(id, target_pos, speed, target_rot, Instant::now())
    }

    /// Stops a moving dynamic object at its current interpolated position.
    pub fn stop_dynamic_object(&self, id: DynamicObjectId) -> bool {
        self.core.borrow_mut().stop_object(id)
    }

    /// Returns `true` if `id` is currently moving.
    pub fn is_dynamic_object_moving(&self, id: DynamicObjectId) -> bool {
        self.core.borrow().is_object_moving(id)
    }

    /// Replaces a texture material slot (`0..16`) on a dynamic object.
    pub fn set_dynamic_object_material(
        &self,
        id: DynamicObjectId,
        index: i32,
        model_id: i32,
        texture_library: impl Into<String>,
        texture_name: impl Into<String>,
        colour: Colour,
    ) -> bool {
        self.core.borrow_mut().set_object_material(
            id,
            index,
            ObjectMaterial::Texture {
                model_id,
                texture_library: texture_library.into(),
                texture_name: texture_name.into(),
                colour,
            },
        )
    }

    /// Replaces a material slot (`0..16`) on a dynamic object with rendered text.
    #[allow(clippy::too_many_arguments)]
    pub fn set_dynamic_object_material_text(
        &self,
        id: DynamicObjectId,
        index: i32,
        text: impl Into<String>,
        size: ObjectMaterialSize,
        font_face: impl Into<String>,
        font_size: i32,
        bold: bool,
        font_colour: Colour,
        background_colour: Colour,
        alignment: ObjectMaterialTextAlign,
    ) -> bool {
        self.core.borrow_mut().set_object_material(
            id,
            index,
            ObjectMaterial::Text {
                text: text.into(),
                size,
                font_face: font_face.into(),
                font_size,
                bold,
                font_colour,
                background_colour,
                alignment,
            },
        )
    }

    /// Removes a material override from slot `index` (`0..16`) and recreates streamed instances.
    pub fn remove_dynamic_object_material(&self, id: DynamicObjectId, index: i32) -> bool {
        self.core.borrow_mut().remove_object_material(id, index)
    }

    /// Returns the stored material override at slot `index`, if any.
    pub fn get_dynamic_object_material(
        &self,
        id: DynamicObjectId,
        index: i32,
    ) -> Option<ObjectMaterial> {
        self.core.borrow().get_object_material(id, index).cloned()
    }

    /// Attaches a dynamic object to `vehicle` at the given local `offset` and `rot`.
    pub fn attach_dynamic_object_to_vehicle(
        &self,
        id: DynamicObjectId,
        vehicle: &Vehicle,
        offset: Vector3,
        rot: Vector3,
    ) -> bool {
        self.core
            .borrow_mut()
            .attach_object_to_vehicle(id, vehicle.get_id(), offset, rot)
    }

    /// Attaches a dynamic object to `player` at the given local `offset` and `rot`.
    pub fn attach_dynamic_object_to_player(
        &self,
        id: DynamicObjectId,
        player: &Player,
        offset: Vector3,
        rot: Vector3,
    ) -> bool {
        self.core
            .borrow_mut()
            .attach_object_to_player(id, player.get_id(), offset, rot)
    }

    /// Attaches a dynamic object to another dynamic object `parent` (cycles are rejected).
    pub fn attach_dynamic_object_to_object(
        &self,
        id: DynamicObjectId,
        parent: DynamicObjectId,
        offset: Vector3,
        rot: Vector3,
    ) -> bool {
        self.core
            .borrow_mut()
            .attach_object_to_object(id, parent, offset, rot)
    }

    /// Detaches a dynamic object from its parent entity.
    pub fn detach_dynamic_object(&self, id: DynamicObjectId) -> bool {
        self.core.borrow_mut().detach_object(id)
    }

    /// Returns the current attachment target of a dynamic object, if attached.
    pub fn get_dynamic_object_attachment(&self, id: DynamicObjectId) -> Option<AttachmentTarget> {
        self.core.borrow().get_object_attachment(id)
    }

    /// Returns `true` if `id` is currently streamed in for `player`.
    pub fn is_dynamic_object_streamed_for(&self, player: &Player, id: DynamicObjectId) -> bool {
        self.core
            .borrow()
            .is_object_streamed_for(player.get_id(), id)
    }

    /// Returns the number of dynamic objects currently streamed in for `player`.
    pub fn streamed_object_count_for(&self, player: &Player) -> usize {
        self.core
            .borrow()
            .streamed_object_count_for(player.get_id())
    }

    /// Returns the raw open.mp `IPlayerObject` handle pointer if `id` is currently streamed for `player`.
    pub fn get_player_object_handle(
        &self,
        player: &Player,
        id: DynamicObjectId,
    ) -> Option<*const std::ffi::c_void> {
        self.core
            .borrow()
            .get_player_engine_object(player.get_id(), id)
            .map(|po| po.get_handle())
    }

    /// Starts interactive object editing on a streamed dynamic object for `player`.
    pub fn edit_dynamic_object(&self, player: &Player, id: DynamicObjectId) -> bool {
        let po = {
            let core = self.core.borrow();
            let Some(po) = core.get_player_engine_object(player.get_id(), id) else {
                return false;
            };
            omp::objects::PlayerObject::new(po.get_handle(), *player)
        };
        player.edit_player_object(&po)
    }

    // -------------------------------------------------------------------------
    // Dynamic Areas
    // -------------------------------------------------------------------------

    /// Creates a new dynamic area.
    pub fn create_dynamic_area(&self, spec: DynamicAreaSpec) -> DynamicAreaId {
        self.core.borrow_mut().create_area(spec)
    }

    /// Destroys a dynamic area.
    pub fn destroy_dynamic_area(&self, id: DynamicAreaId) -> bool {
        self.core.borrow_mut().destroy_area(id)
    }

    /// Returns `true` if `id` refers to an existing dynamic area.
    pub fn is_valid_dynamic_area(&self, id: DynamicAreaId) -> bool {
        self.core.borrow().is_valid_area(id)
    }

    /// Returns the total number of dynamic areas.
    pub fn dynamic_area_count(&self) -> usize {
        self.core.borrow().area_count()
    }

    /// Returns a clone of the current geometry of a dynamic area.
    pub fn get_dynamic_area_shape(&self, id: DynamicAreaId) -> Option<AreaShape> {
        self.core
            .borrow()
            .get_area_spec(id)
            .map(|s| s.shape.clone())
    }

    /// Replaces the geometry of an existing dynamic area.
    pub fn set_dynamic_area_shape(&self, id: DynamicAreaId, shape: AreaShape) -> bool {
        self.core.borrow_mut().set_area_shape(id, shape)
    }

    /// Updates the virtual world filter of a dynamic area.
    pub fn set_dynamic_area_worlds(
        &self,
        id: DynamicAreaId,
        worlds: impl Into<Filter<i32>>,
    ) -> bool {
        self.core.borrow_mut().set_area_worlds(id, worlds.into())
    }

    /// Updates the interior filter of a dynamic area.
    pub fn set_dynamic_area_interiors(
        &self,
        id: DynamicAreaId,
        interiors: impl Into<Filter<i32>>,
    ) -> bool {
        self.core
            .borrow_mut()
            .set_area_interiors(id, interiors.into())
    }

    /// Updates the player filter of a dynamic area.
    pub fn set_dynamic_area_players(
        &self,
        id: DynamicAreaId,
        players: impl Into<Filter<i32>>,
    ) -> bool {
        self.core.borrow_mut().set_area_players(id, players.into())
    }

    /// Updates the callback ordering priority of a dynamic area.
    pub fn set_dynamic_area_priority(&self, id: DynamicAreaId, priority: i32) -> bool {
        self.core.borrow_mut().set_area_priority(id, priority)
    }

    /// Attaches a dynamic area to `vehicle` (tracking `vehicle_pos + offset`).
    pub fn attach_dynamic_area_to_vehicle(
        &self,
        id: DynamicAreaId,
        vehicle: &Vehicle,
        offset: Vector3,
    ) -> bool {
        self.core
            .borrow_mut()
            .attach_area_to_vehicle(id, vehicle.get_id(), offset)
    }

    /// Attaches a dynamic area to `player` (tracking `player_pos + offset`).
    pub fn attach_dynamic_area_to_player(
        &self,
        id: DynamicAreaId,
        player: &Player,
        offset: Vector3,
    ) -> bool {
        self.core
            .borrow_mut()
            .attach_area_to_player(id, player.get_id(), offset)
    }

    /// Attaches a dynamic area to dynamic object `object` (tracking `object_pos + offset`).
    pub fn attach_dynamic_area_to_object(
        &self,
        id: DynamicAreaId,
        object: DynamicObjectId,
        offset: Vector3,
    ) -> bool {
        self.core
            .borrow_mut()
            .attach_area_to_object(id, object, offset)
    }

    /// Detaches a dynamic area from its parent entity.
    pub fn detach_dynamic_area(&self, id: DynamicAreaId) -> bool {
        self.core.borrow_mut().detach_area(id)
    }

    /// Returns `true` if `player` is currently tracked inside `area`.
    pub fn is_player_in_dynamic_area(&self, player: &Player, area: DynamicAreaId) -> bool {
        self.core.borrow().is_player_in_area(player.get_id(), area)
    }

    /// Returns `true` if `player` is currently inside at least one dynamic area.
    pub fn is_player_in_any_dynamic_area(&self, player: &Player) -> bool {
        self.core.borrow().is_player_in_any_area(player.get_id())
    }

    /// Returns all dynamic areas `player` is currently inside.
    pub fn get_player_dynamic_areas(&self, player: &Player) -> Vec<DynamicAreaId> {
        self.core.borrow().player_areas(player.get_id())
    }

    /// Geometrically tests whether `point` lies inside `area`.
    pub fn is_point_in_dynamic_area(&self, area: DynamicAreaId, point: Vector3) -> bool {
        self.core.borrow().is_point_in_area(area, point)
    }

    /// Returns all dynamic areas containing `point`, ordered by priority descending.
    pub fn get_dynamic_areas_for_point(&self, point: Vector3) -> Vec<DynamicAreaId> {
        self.core.borrow().areas_for_point(point)
    }

    // -------------------------------------------------------------------------
    // Dynamic 3D Text Labels
    // -------------------------------------------------------------------------

    /// Creates a new dynamic 3D text label.
    pub fn create_dynamic_text_label(&self, spec: DynamicTextLabelSpec) -> DynamicTextLabelId {
        self.core.borrow_mut().create_text_label(spec)
    }

    /// Destroys a dynamic 3D text label.
    pub fn destroy_dynamic_text_label(&self, id: DynamicTextLabelId) -> bool {
        self.core.borrow_mut().destroy_text_label(id)
    }

    /// Returns `true` if `id` refers to an existing dynamic 3D text label.
    pub fn is_valid_dynamic_text_label(&self, id: DynamicTextLabelId) -> bool {
        self.core.borrow().is_valid_text_label(id)
    }

    /// Returns the total number of dynamic 3D text labels in the pool.
    pub fn dynamic_text_label_count(&self) -> usize {
        self.core.borrow().text_label_count()
    }

    /// Updates a dynamic 3D text label's colour and text live for all streaming players.
    pub fn update_dynamic_text_label_text(
        &self,
        id: DynamicTextLabelId,
        colour: Colour,
        text: impl Into<String>,
    ) -> bool {
        self.core
            .borrow_mut()
            .update_text_label_text(id, colour, text)
    }

    /// Updates a dynamic 3D text label's position (or attachment offset).
    pub fn set_dynamic_text_label_pos(&self, id: DynamicTextLabelId, pos: Vector3) -> bool {
        self.core.borrow_mut().set_text_label_pos(id, pos)
    }

    /// Updates the virtual world filter of a dynamic 3D text label.
    pub fn set_dynamic_text_label_worlds(
        &self,
        id: DynamicTextLabelId,
        worlds: impl Into<Filter<i32>>,
    ) -> bool {
        self.core
            .borrow_mut()
            .set_text_label_worlds(id, worlds.into())
    }

    /// Updates the interior filter of a dynamic 3D text label.
    pub fn set_dynamic_text_label_interiors(
        &self,
        id: DynamicTextLabelId,
        interiors: impl Into<Filter<i32>>,
    ) -> bool {
        self.core
            .borrow_mut()
            .set_text_label_interiors(id, interiors.into())
    }

    /// Updates the player filter of a dynamic 3D text label.
    pub fn set_dynamic_text_label_players(
        &self,
        id: DynamicTextLabelId,
        players: impl Into<Filter<i32>>,
    ) -> bool {
        self.core
            .borrow_mut()
            .set_text_label_players(id, players.into())
    }

    /// Updates the eviction priority of a dynamic 3D text label.
    pub fn set_dynamic_text_label_priority(&self, id: DynamicTextLabelId, priority: i32) -> bool {
        self.core.borrow_mut().set_text_label_priority(id, priority)
    }

    /// Returns `true` if `id` is currently streamed in for `player`.
    pub fn is_dynamic_text_label_streamed_for(
        &self,
        player: &Player,
        id: DynamicTextLabelId,
    ) -> bool {
        self.core
            .borrow()
            .is_text_label_streamed_for(player.get_id(), id)
    }

    /// Returns the number of dynamic 3D text labels streamed in for `player`.
    pub fn streamed_text_label_count_for(&self, player: &Player) -> usize {
        self.core
            .borrow()
            .streamed_text_label_count_for(player.get_id())
    }

    // -------------------------------------------------------------------------
    // Dynamic Map Icons
    // -------------------------------------------------------------------------

    /// Creates a new dynamic map icon.
    pub fn create_dynamic_map_icon(&self, spec: DynamicMapIconSpec) -> DynamicMapIconId {
        self.core.borrow_mut().create_map_icon(spec)
    }

    /// Destroys a dynamic map icon.
    pub fn destroy_dynamic_map_icon(&self, id: DynamicMapIconId) -> bool {
        self.core.borrow_mut().destroy_map_icon(id)
    }

    /// Returns `true` if `id` refers to an existing dynamic map icon.
    pub fn is_valid_dynamic_map_icon(&self, id: DynamicMapIconId) -> bool {
        self.core.borrow().is_valid_map_icon(id)
    }

    /// Returns the total number of dynamic map icons in the pool.
    pub fn dynamic_map_icon_count(&self) -> usize {
        self.core.borrow().map_icon_count()
    }

    /// Updates a dynamic map icon's world position.
    pub fn set_dynamic_map_icon_pos(&self, id: DynamicMapIconId, pos: Vector3) -> bool {
        self.core.borrow_mut().set_map_icon_pos(id, pos)
    }

    /// Updates the virtual world filter of a dynamic map icon.
    pub fn set_dynamic_map_icon_worlds(
        &self,
        id: DynamicMapIconId,
        worlds: impl Into<Filter<i32>>,
    ) -> bool {
        self.core
            .borrow_mut()
            .set_map_icon_worlds(id, worlds.into())
    }

    /// Updates the interior filter of a dynamic map icon.
    pub fn set_dynamic_map_icon_interiors(
        &self,
        id: DynamicMapIconId,
        interiors: impl Into<Filter<i32>>,
    ) -> bool {
        self.core
            .borrow_mut()
            .set_map_icon_interiors(id, interiors.into())
    }

    /// Updates the player filter of a dynamic map icon.
    pub fn set_dynamic_map_icon_players(
        &self,
        id: DynamicMapIconId,
        players: impl Into<Filter<i32>>,
    ) -> bool {
        self.core
            .borrow_mut()
            .set_map_icon_players(id, players.into())
    }

    /// Updates the eviction priority of a dynamic map icon.
    pub fn set_dynamic_map_icon_priority(&self, id: DynamicMapIconId, priority: i32) -> bool {
        self.core.borrow_mut().set_map_icon_priority(id, priority)
    }

    /// Returns `true` if `id` is currently streamed in for `player`.
    pub fn is_dynamic_map_icon_streamed_for(&self, player: &Player, id: DynamicMapIconId) -> bool {
        self.core
            .borrow()
            .is_map_icon_streamed_for(player.get_id(), id)
    }

    /// Returns the number of dynamic map icons currently streamed in for `player`.
    pub fn streamed_map_icon_count_for(&self, player: &Player) -> usize {
        self.core
            .borrow()
            .streamed_map_icon_count_for(player.get_id())
    }

    // -------------------------------------------------------------------------
    // Dynamic Checkpoints & Race Checkpoints
    // -------------------------------------------------------------------------

    /// Creates a new dynamic checkpoint.
    pub fn create_dynamic_checkpoint(&self, spec: DynamicCheckpointSpec) -> DynamicCheckpointId {
        self.core.borrow_mut().create_checkpoint(spec)
    }

    /// Destroys a dynamic checkpoint.
    pub fn destroy_dynamic_checkpoint(&self, id: DynamicCheckpointId) -> bool {
        self.core.borrow_mut().destroy_checkpoint(id)
    }

    /// Returns `true` if `id` refers to an existing dynamic checkpoint.
    pub fn is_valid_dynamic_checkpoint(&self, id: DynamicCheckpointId) -> bool {
        self.core.borrow().is_valid_checkpoint(id)
    }

    /// Returns the total number of dynamic checkpoints in the pool.
    pub fn dynamic_checkpoint_count(&self) -> usize {
        self.core.borrow().checkpoint_count()
    }

    /// Updates a dynamic checkpoint's world position.
    pub fn set_dynamic_checkpoint_pos(&self, id: DynamicCheckpointId, pos: Vector3) -> bool {
        self.core.borrow_mut().set_checkpoint_pos(id, pos)
    }

    /// Updates a dynamic checkpoint's radius/size.
    pub fn set_dynamic_checkpoint_size(&self, id: DynamicCheckpointId, size: f32) -> bool {
        self.core.borrow_mut().set_checkpoint_size(id, size)
    }

    /// Updates the virtual world filter of a dynamic checkpoint.
    pub fn set_dynamic_checkpoint_worlds(
        &self,
        id: DynamicCheckpointId,
        worlds: impl Into<Filter<i32>>,
    ) -> bool {
        self.core
            .borrow_mut()
            .set_checkpoint_worlds(id, worlds.into())
    }

    /// Updates the interior filter of a dynamic checkpoint.
    pub fn set_dynamic_checkpoint_interiors(
        &self,
        id: DynamicCheckpointId,
        interiors: impl Into<Filter<i32>>,
    ) -> bool {
        self.core
            .borrow_mut()
            .set_checkpoint_interiors(id, interiors.into())
    }

    /// Updates the player filter of a dynamic checkpoint.
    pub fn set_dynamic_checkpoint_players(
        &self,
        id: DynamicCheckpointId,
        players: impl Into<Filter<i32>>,
    ) -> bool {
        self.core
            .borrow_mut()
            .set_checkpoint_players(id, players.into())
    }

    /// Returns the dynamic checkpoint currently visible to `player`, if any.
    pub fn get_player_visible_dynamic_checkpoint(
        &self,
        player: &Player,
    ) -> Option<DynamicCheckpointId> {
        self.core.borrow().visible_checkpoint_for(player.get_id())
    }

    /// Returns `true` if `player` is currently standing inside `id`.
    pub fn is_player_in_dynamic_checkpoint(
        &self,
        player: &Player,
        id: DynamicCheckpointId,
    ) -> bool {
        self.core
            .borrow()
            .is_player_in_checkpoint(player.get_id(), id)
    }

    /// Creates a new dynamic race checkpoint.
    pub fn create_dynamic_race_checkpoint(
        &self,
        spec: DynamicRaceCheckpointSpec,
    ) -> DynamicRaceCheckpointId {
        self.core.borrow_mut().create_race_checkpoint(spec)
    }

    /// Destroys a dynamic race checkpoint.
    pub fn destroy_dynamic_race_checkpoint(&self, id: DynamicRaceCheckpointId) -> bool {
        self.core.borrow_mut().destroy_race_checkpoint(id)
    }

    /// Returns `true` if `id` refers to an existing dynamic race checkpoint.
    pub fn is_valid_dynamic_race_checkpoint(&self, id: DynamicRaceCheckpointId) -> bool {
        self.core.borrow().is_valid_race_checkpoint(id)
    }

    /// Returns the total number of dynamic race checkpoints in the pool.
    pub fn dynamic_race_checkpoint_count(&self) -> usize {
        self.core.borrow().race_checkpoint_count()
    }

    /// Updates a dynamic race checkpoint's world position.
    pub fn set_dynamic_race_checkpoint_pos(
        &self,
        id: DynamicRaceCheckpointId,
        pos: Vector3,
    ) -> bool {
        self.core.borrow_mut().set_race_checkpoint_pos(id, pos)
    }

    /// Updates the next-checkpoint target position used for arrow direction.
    pub fn set_dynamic_race_checkpoint_next_pos(
        &self,
        id: DynamicRaceCheckpointId,
        next_pos: Vector3,
    ) -> bool {
        self.core
            .borrow_mut()
            .set_race_checkpoint_next_pos(id, next_pos)
    }

    /// Updates the virtual world filter of a dynamic race checkpoint.
    pub fn set_dynamic_race_checkpoint_worlds(
        &self,
        id: DynamicRaceCheckpointId,
        worlds: impl Into<Filter<i32>>,
    ) -> bool {
        self.core
            .borrow_mut()
            .set_race_checkpoint_worlds(id, worlds.into())
    }

    /// Updates the interior filter of a dynamic race checkpoint.
    pub fn set_dynamic_race_checkpoint_interiors(
        &self,
        id: DynamicRaceCheckpointId,
        interiors: impl Into<Filter<i32>>,
    ) -> bool {
        self.core
            .borrow_mut()
            .set_race_checkpoint_interiors(id, interiors.into())
    }

    /// Updates the player filter of a dynamic race checkpoint.
    pub fn set_dynamic_race_checkpoint_players(
        &self,
        id: DynamicRaceCheckpointId,
        players: impl Into<Filter<i32>>,
    ) -> bool {
        self.core
            .borrow_mut()
            .set_race_checkpoint_players(id, players.into())
    }

    /// Returns the dynamic race checkpoint currently visible to `player`, if any.
    pub fn get_player_visible_dynamic_race_checkpoint(
        &self,
        player: &Player,
    ) -> Option<DynamicRaceCheckpointId> {
        self.core
            .borrow()
            .visible_race_checkpoint_for(player.get_id())
    }

    /// Returns `true` if `player` is currently standing inside race checkpoint `id`.
    pub fn is_player_in_dynamic_race_checkpoint(
        &self,
        player: &Player,
        id: DynamicRaceCheckpointId,
    ) -> bool {
        self.core
            .borrow()
            .is_player_in_race_checkpoint(player.get_id(), id)
    }

    // -------------------------------------------------------------------------
    // Dynamic Pickups & Actors (Global Pools)
    // -------------------------------------------------------------------------

    /// Creates a new dynamic pickup.
    pub fn create_dynamic_pickup(&self, spec: DynamicPickupSpec) -> DynamicPickupId {
        self.core.borrow_mut().create_pickup(spec)
    }

    /// Destroys a dynamic pickup and removes any active engine pickup.
    pub fn destroy_dynamic_pickup(&self, id: DynamicPickupId) -> bool {
        self.core.borrow_mut().destroy_pickup(id)
    }

    /// Returns `true` if `id` refers to an existing dynamic pickup.
    pub fn is_valid_dynamic_pickup(&self, id: DynamicPickupId) -> bool {
        self.core.borrow().is_valid_pickup(id)
    }

    /// Returns the total number of dynamic pickups in the pool.
    pub fn dynamic_pickup_count(&self) -> usize {
        self.core.borrow().pickup_count()
    }

    /// Returns the number of pickups currently active in the server engine pool.
    pub fn streamed_pickup_count(&self) -> usize {
        self.core.borrow().streamed_pickup_count()
    }

    /// Returns `true` if `id` currently has an active engine pickup spawned.
    pub fn is_dynamic_pickup_streamed(&self, id: DynamicPickupId) -> bool {
        self.core.borrow().is_pickup_streamed(id)
    }

    /// Updates a dynamic pickup's world position.
    pub fn set_dynamic_pickup_pos(&self, id: DynamicPickupId, pos: Vector3) -> bool {
        self.core.borrow_mut().set_pickup_pos(id, pos)
    }

    /// Updates a dynamic pickup's model ID.
    pub fn set_dynamic_pickup_model(&self, id: DynamicPickupId, model_id: i32) -> bool {
        self.core.borrow_mut().set_pickup_model(id, model_id)
    }

    /// Updates a dynamic pickup's behaviour type.
    pub fn set_dynamic_pickup_type(&self, id: DynamicPickupId, pickup_type: i32) -> bool {
        self.core.borrow_mut().set_pickup_type(id, pickup_type)
    }

    /// Updates the virtual world filter of a dynamic pickup.
    pub fn set_dynamic_pickup_worlds(
        &self,
        id: DynamicPickupId,
        worlds: impl Into<Filter<i32>>,
    ) -> bool {
        self.core.borrow_mut().set_pickup_worlds(id, worlds.into())
    }

    /// Updates the interior filter of a dynamic pickup.
    pub fn set_dynamic_pickup_interiors(
        &self,
        id: DynamicPickupId,
        interiors: impl Into<Filter<i32>>,
    ) -> bool {
        self.core
            .borrow_mut()
            .set_pickup_interiors(id, interiors.into())
    }

    /// Updates the player filter of a dynamic pickup.
    pub fn set_dynamic_pickup_players(
        &self,
        id: DynamicPickupId,
        players: impl Into<Filter<i32>>,
    ) -> bool {
        self.core
            .borrow_mut()
            .set_pickup_players(id, players.into())
    }

    /// Updates the global pool priority of a dynamic pickup.
    pub fn set_dynamic_pickup_priority(&self, id: DynamicPickupId, priority: i32) -> bool {
        self.core.borrow_mut().set_pickup_priority(id, priority)
    }

    /// Creates a new dynamic actor.
    pub fn create_dynamic_actor(&self, spec: DynamicActorSpec) -> DynamicActorId {
        self.core.borrow_mut().create_actor(spec)
    }

    /// Destroys a dynamic actor and removes any active engine actor.
    pub fn destroy_dynamic_actor(&self, id: DynamicActorId) -> bool {
        self.core.borrow_mut().destroy_actor(id)
    }

    /// Returns `true` if `id` refers to an existing dynamic actor.
    pub fn is_valid_dynamic_actor(&self, id: DynamicActorId) -> bool {
        self.core.borrow().is_valid_actor(id)
    }

    /// Returns the total number of dynamic actors in the pool.
    pub fn dynamic_actor_count(&self) -> usize {
        self.core.borrow().actor_count()
    }

    /// Returns the number of actors currently active in the server engine pool.
    pub fn streamed_actor_count(&self) -> usize {
        self.core.borrow().streamed_actor_count()
    }

    /// Returns `true` if `id` currently has an active engine actor spawned.
    pub fn is_dynamic_actor_streamed(&self, id: DynamicActorId) -> bool {
        self.core.borrow().is_actor_streamed(id)
    }

    /// Updates a dynamic actor's world position.
    pub fn set_dynamic_actor_pos(&self, id: DynamicActorId, pos: Vector3) -> bool {
        self.core.borrow_mut().set_actor_pos(id, pos)
    }

    /// Updates a dynamic actor's facing angle in degrees.
    pub fn set_dynamic_actor_facing_angle(&self, id: DynamicActorId, angle: f32) -> bool {
        self.core.borrow_mut().set_actor_facing_angle(id, angle)
    }

    /// Updates a dynamic actor's ped skin ID.
    pub fn set_dynamic_actor_skin(&self, id: DynamicActorId, skin: i32) -> bool {
        self.core.borrow_mut().set_actor_skin(id, skin)
    }

    /// Updates whether a dynamic actor is invulnerable.
    pub fn set_dynamic_actor_invulnerable(&self, id: DynamicActorId, invulnerable: bool) -> bool {
        self.core
            .borrow_mut()
            .set_actor_invulnerable(id, invulnerable)
    }

    /// Updates a dynamic actor's health.
    pub fn set_dynamic_actor_health(&self, id: DynamicActorId, health: f32) -> bool {
        self.core.borrow_mut().set_actor_health(id, health)
    }

    /// Applies (or clears with `None`) an animation on a dynamic actor.
    pub fn set_dynamic_actor_animation(
        &self,
        id: DynamicActorId,
        animation: Option<AnimationData>,
    ) -> bool {
        self.core.borrow_mut().set_actor_animation(id, animation)
    }

    /// Updates the virtual world filter of a dynamic actor.
    pub fn set_dynamic_actor_worlds(
        &self,
        id: DynamicActorId,
        worlds: impl Into<Filter<i32>>,
    ) -> bool {
        self.core.borrow_mut().set_actor_worlds(id, worlds.into())
    }

    /// Updates the interior filter of a dynamic actor.
    pub fn set_dynamic_actor_interiors(
        &self,
        id: DynamicActorId,
        interiors: impl Into<Filter<i32>>,
    ) -> bool {
        self.core
            .borrow_mut()
            .set_actor_interiors(id, interiors.into())
    }

    /// Updates the player filter of a dynamic actor.
    pub fn set_dynamic_actor_players(
        &self,
        id: DynamicActorId,
        players: impl Into<Filter<i32>>,
    ) -> bool {
        self.core.borrow_mut().set_actor_players(id, players.into())
    }

    /// Updates the global pool priority of a dynamic actor.
    pub fn set_dynamic_actor_priority(&self, id: DynamicActorId, priority: i32) -> bool {
        self.core.borrow_mut().set_actor_priority(id, priority)
    }

    // -------------------------------------------------------------------------
    // Per-Item Extra User Data & Manual Update
    // -------------------------------------------------------------------------

    /// Attaches typed custom data to any valid dynamic item handle.
    ///
    /// Automatically removed when the item is destroyed.
    pub fn set_extra<I: StreamerItemId, T: 'static>(&self, id: I, value: T) -> bool {
        self.core.borrow_mut().set_extra(id, value)
    }

    /// Borrows attached custom data of type `T` immutably.
    pub fn with_extra<I: StreamerItemId, T: 'static, R>(
        &self,
        id: I,
        f: impl FnOnce(&T) -> R,
    ) -> Option<R> {
        let core = self.core.borrow();
        core.get_extra::<I, T>(id).map(f)
    }

    /// Borrows attached custom data of type `T` mutably.
    pub fn with_extra_mut<I: StreamerItemId, T: 'static, R>(
        &self,
        id: I,
        f: impl FnOnce(&mut T) -> R,
    ) -> Option<R> {
        let mut core = self.core.borrow_mut();
        core.get_extra_mut::<I, T>(id).map(f)
    }

    /// Returns a cloned copy of attached custom data of type `T`.
    pub fn get_extra_cloned<I: StreamerItemId, T: Clone + 'static>(&self, id: I) -> Option<T> {
        self.core.borrow().get_extra::<I, T>(id).cloned()
    }

    /// Removes and returns attached custom data of type `T`.
    pub fn take_extra<I: StreamerItemId, T: 'static>(&self, id: I) -> Option<T> {
        self.core.borrow_mut().take_extra::<I, T>(id)
    }

    /// Removes any attached custom data from `id`.
    pub fn remove_extra<I: StreamerItemId>(&self, id: I) -> bool {
        self.core.borrow_mut().remove_extra(id)
    }

    /// Pawn-style integer tag convenience (`E_STREAMER_EXTRA_ID` equivalent).
    pub fn set_extra_id<I: StreamerItemId>(&self, id: I, extra_id: i32) -> bool {
        self.set_extra(id, ExtraId(extra_id))
    }

    /// Reads the integer tag previously attached via [`set_extra_id`](Self::set_extra_id).
    pub fn get_extra_id<I: StreamerItemId>(&self, id: I) -> Option<i32> {
        self.with_extra::<I, ExtraId, i32>(id, |e| e.0)
    }

    /// Forces an immediate streaming pass for `player` (useful right after teleporting).
    pub fn update_for_player(&self, player: Player) {
        self.core
            .borrow_mut()
            .update_player(player.get_id(), player, Instant::now());
    }

    /// Forces an immediate streaming pass for `player` at an explicit destination.
    ///
    /// Useful right after calling `Player::set_pos` / `Player::set_virtual_world` /
    /// `Player::set_interior` because `open.mp` defers state mutations until the next tick;
    /// pre-streaming at `pos` ensures floors and interiors are ready immediately. Passing `None`
    /// for `world` or `interior` keeps the player's current world or interior.
    pub fn update_for_player_at(
        &self,
        player: Player,
        pos: Vector3,
        world: Option<i32>,
        interior: Option<i32>,
    ) {
        self.core.borrow_mut().update_player_at_pos(
            player.get_id(),
            player,
            pos,
            world,
            interior,
            Instant::now(),
        );
    }

    /// Toggles whether a specific dynamic item is visible/streamable for `player`.
    ///
    /// Returns `false` if the player is disconnected or the item does not exist.
    pub fn toggle_item<I: StreamerItemId>(&self, player: &Player, id: I, visible: bool) -> bool {
        self.core
            .borrow_mut()
            .toggle_item(player.get_id(), id, visible)
    }

    /// Returns whether `id` is currently enabled for `player`, or `None` if either is invalid.
    pub fn is_item_toggled<I: StreamerItemId>(&self, player: &Player, id: I) -> Option<bool> {
        self.core.borrow().is_item_toggled(player.get_id(), id)
    }

    /// Toggles all items of `item_type` for `player` and clears per-item overrides of that type.
    ///
    /// Returns `false` if the player is not currently tracked by the streamer.
    pub fn toggle_all_items(&self, player: &Player, item_type: ItemType, visible: bool) -> bool {
        self.core
            .borrow_mut()
            .toggle_all_items(player.get_id(), item_type, visible)
    }

    /// Returns whether `item_type` is globally enabled for `player`, or `None` if untracked.
    pub fn is_all_items_toggled(&self, player: &Player, item_type: ItemType) -> Option<bool> {
        self.core
            .borrow()
            .is_all_items_toggled(player.get_id(), item_type)
    }
}
