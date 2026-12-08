use omp::checkpoint::RaceCheckpointType;
use omp::players::MapIconStyle;
use omp::types::animationdata::AnimationData;
use omp::types::colour::Colour;
use omp::types::vector::Vector3;

use crate::arena::Handle;
use crate::filter::Filter;

/// Maximum number of client map icon slots (`0..100`) per player.
pub const MAX_PLAYER_MAP_ICON_SLOTS: usize = 100;

/// Marker type for [`DynamicTextLabelId`].
pub enum TextLabelTag {}
/// Typed generational identifier for a streamed 3D text label.
pub type DynamicTextLabelId = Handle<TextLabelTag>;

/// Marker type for [`DynamicMapIconId`].
pub enum MapIconTag {}
/// Typed generational identifier for a streamed map icon.
pub type DynamicMapIconId = Handle<MapIconTag>;

/// Marker type for [`DynamicCheckpointId`].
pub enum CheckpointTag {}
/// Typed generational identifier for a streamed checkpoint.
pub type DynamicCheckpointId = Handle<CheckpointTag>;

/// Marker type for [`DynamicRaceCheckpointId`].
pub enum RaceCheckpointTag {}
/// Typed generational identifier for a streamed race checkpoint.
pub type DynamicRaceCheckpointId = Handle<RaceCheckpointTag>;

/// Marker type for [`DynamicPickupId`].
pub enum PickupTag {}
/// Typed generational identifier for a streamed pickup.
pub type DynamicPickupId = Handle<PickupTag>;

/// Marker type for [`DynamicActorId`].
pub enum ActorTag {}
/// Typed generational identifier for a streamed actor.
pub type DynamicActorId = Handle<ActorTag>;

/// Attachment parent for a dynamic 3D text label.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextLabelAttachment {
    /// Attached to a connected player ID (`pos` acts as relative offset).
    Player(i32),
    /// Attached to a vehicle ID (`pos` acts as relative offset).
    Vehicle(i32),
}

/// Configuration for a streamed 3D text label.
#[derive(Clone, Debug)]
pub struct DynamicTextLabelSpec {
    /// Label text content.
    pub text: String,
    /// Text colour.
    pub colour: Colour,
    /// World position (or relative offset when [`attachment`](Self::attachment) is set).
    pub pos: Vector3,
    /// Client draw distance.
    pub draw_distance: f32,
    /// Whether world geometry blocks line-of-sight rendering.
    pub test_los: bool,
    /// Maximum streaming radius from a player.
    pub stream_distance: f32,
    /// Virtual world visibility filter.
    pub worlds: Filter<i32>,
    /// Interior visibility filter.
    pub interiors: Filter<i32>,
    /// Per-player visibility filter.
    pub players: Filter<i32>,
    /// Eviction priority (higher wins).
    pub priority: i32,
    /// Optional player/vehicle attachment parent.
    pub attachment: Option<TextLabelAttachment>,
}

impl DynamicTextLabelSpec {
    /// Creates a 3D text label spec with default `stream_distance = 200.0` and `Filter::All`.
    pub fn new(text: impl Into<String>, colour: Colour, pos: Vector3, draw_distance: f32) -> Self {
        Self {
            text: text.into(),
            colour,
            pos,
            draw_distance,
            test_los: false,
            stream_distance: 200.0,
            worlds: Filter::All,
            interiors: Filter::All,
            players: Filter::All,
            priority: 0,
            attachment: None,
        }
    }

    /// Toggles line-of-sight occlusion checking.
    pub fn test_los(mut self, enabled: bool) -> Self {
        self.test_los = enabled;
        self
    }

    /// Sets the streaming radius in world units.
    pub fn stream_distance(mut self, distance: f32) -> Self {
        self.stream_distance = distance;
        self
    }

    /// Restricts visibility to specific virtual world(s).
    pub fn worlds(mut self, worlds: impl Into<Filter<i32>>) -> Self {
        self.worlds = worlds.into();
        self
    }

    /// Restricts visibility to specific interior(s).
    pub fn interiors(mut self, interiors: impl Into<Filter<i32>>) -> Self {
        self.interiors = interiors.into();
        self
    }

    /// Restricts visibility to specific player ID(s).
    pub fn players(mut self, players: impl Into<Filter<i32>>) -> Self {
        self.players = players.into();
        self
    }

    /// Sets eviction priority (higher wins).
    pub fn priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }

    /// Attaches this label to `player_id` (using `pos` as the local offset).
    pub fn attached_to_player(mut self, player_id: i32) -> Self {
        self.attachment = Some(TextLabelAttachment::Player(player_id));
        self
    }

    /// Attaches this label to `vehicle_id` (using `pos` as the local offset).
    pub fn attached_to_vehicle(mut self, vehicle_id: i32) -> Self {
        self.attachment = Some(TextLabelAttachment::Vehicle(vehicle_id));
        self
    }
}

#[derive(Clone, Debug)]
pub(crate) struct DynamicTextLabel {
    pub spec: DynamicTextLabelSpec,
    pub world_pos: Vector3,
    pub text_rev: u64,
    pub recreate_rev: u64,
}

impl DynamicTextLabel {
    pub fn new(spec: DynamicTextLabelSpec) -> Self {
        let world_pos = spec.pos;
        Self {
            spec,
            world_pos,
            text_rev: 0,
            recreate_rev: 0,
        }
    }
}

/// Configuration for a streamed map icon (up to 100 visible slots per player).
#[derive(Clone, Debug)]
pub struct DynamicMapIconSpec {
    /// World position of the icon.
    pub pos: Vector3,
    /// SA-MP radar icon type ID.
    pub icon_type: i32,
    /// Icon colour (used for marker type `0` / square icons).
    pub colour: Colour,
    /// Map icon display style (`Local`, `Global`, etc.).
    pub style: MapIconStyle,
    /// Maximum streaming radius from a player.
    pub stream_distance: f32,
    /// Virtual world visibility filter.
    pub worlds: Filter<i32>,
    /// Interior visibility filter.
    pub interiors: Filter<i32>,
    /// Per-player visibility filter.
    pub players: Filter<i32>,
    /// Eviction priority (higher wins).
    pub priority: i32,
}

impl DynamicMapIconSpec {
    /// Creates a map icon spec with `MapIconStyle::Local` and `stream_distance = 200.0`.
    pub fn new(pos: Vector3, icon_type: i32, colour: Colour) -> Self {
        Self {
            pos,
            icon_type,
            colour,
            style: MapIconStyle::Local,
            stream_distance: 200.0,
            worlds: Filter::All,
            interiors: Filter::All,
            players: Filter::All,
            priority: 0,
        }
    }

    /// Sets the map icon display style.
    pub fn style(mut self, style: MapIconStyle) -> Self {
        self.style = style;
        self
    }

    /// Sets the streaming radius in world units.
    pub fn stream_distance(mut self, distance: f32) -> Self {
        self.stream_distance = distance;
        self
    }

    /// Restricts visibility to specific virtual world(s).
    pub fn worlds(mut self, worlds: impl Into<Filter<i32>>) -> Self {
        self.worlds = worlds.into();
        self
    }

    /// Restricts visibility to specific interior(s).
    pub fn interiors(mut self, interiors: impl Into<Filter<i32>>) -> Self {
        self.interiors = interiors.into();
        self
    }

    /// Restricts visibility to specific player ID(s).
    pub fn players(mut self, players: impl Into<Filter<i32>>) -> Self {
        self.players = players.into();
        self
    }

    /// Sets eviction priority (higher wins).
    pub fn priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }
}

#[derive(Clone, Debug)]
pub(crate) struct DynamicMapIcon {
    pub spec: DynamicMapIconSpec,
    pub rev: u64,
}

impl DynamicMapIcon {
    pub fn new(spec: DynamicMapIconSpec) -> Self {
        Self { spec, rev: 0 }
    }
}

/// Configuration for a streamed checkpoint (at most 1 visible per player).
#[derive(Clone, Debug)]
pub struct DynamicCheckpointSpec {
    /// World centre position.
    pub pos: Vector3,
    /// Checkpoint radius/diameter on client.
    pub size: f32,
    /// Maximum streaming radius from a player.
    pub stream_distance: f32,
    /// Virtual world visibility filter.
    pub worlds: Filter<i32>,
    /// Interior visibility filter.
    pub interiors: Filter<i32>,
    /// Per-player visibility filter.
    pub players: Filter<i32>,
    /// Selection priority (higher wins the single active checkpoint slot).
    pub priority: i32,
}

impl DynamicCheckpointSpec {
    /// Creates a checkpoint spec with default `stream_distance = 200.0` and `Filter::All`.
    pub fn new(pos: Vector3, size: f32) -> Self {
        Self {
            pos,
            size,
            stream_distance: 200.0,
            worlds: Filter::All,
            interiors: Filter::All,
            players: Filter::All,
            priority: 0,
        }
    }

    /// Sets the streaming radius in world units.
    pub fn stream_distance(mut self, distance: f32) -> Self {
        self.stream_distance = distance;
        self
    }

    /// Restricts visibility to specific virtual world(s).
    pub fn worlds(mut self, worlds: impl Into<Filter<i32>>) -> Self {
        self.worlds = worlds.into();
        self
    }

    /// Restricts visibility to specific interior(s).
    pub fn interiors(mut self, interiors: impl Into<Filter<i32>>) -> Self {
        self.interiors = interiors.into();
        self
    }

    /// Restricts visibility to specific player ID(s).
    pub fn players(mut self, players: impl Into<Filter<i32>>) -> Self {
        self.players = players.into();
        self
    }

    /// Sets selection priority (higher wins).
    pub fn priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }
}

#[derive(Clone, Debug)]
pub(crate) struct DynamicCheckpoint {
    pub spec: DynamicCheckpointSpec,
    pub rev: u64,
}

impl DynamicCheckpoint {
    pub fn new(spec: DynamicCheckpointSpec) -> Self {
        Self { spec, rev: 0 }
    }
}

/// Configuration for a streamed race checkpoint (at most 1 visible per player).
#[derive(Clone, Debug)]
pub struct DynamicRaceCheckpointSpec {
    /// Race checkpoint visual type (`Normal`, `Finish`, `AirNormal`, etc.).
    pub cp_type: RaceCheckpointType,
    /// World centre position.
    pub pos: Vector3,
    /// Next checkpoint position (controls arrow direction).
    pub next_pos: Vector3,
    /// Checkpoint radius.
    pub size: f32,
    /// Maximum streaming radius from a player.
    pub stream_distance: f32,
    /// Virtual world visibility filter.
    pub worlds: Filter<i32>,
    /// Interior visibility filter.
    pub interiors: Filter<i32>,
    /// Per-player visibility filter.
    pub players: Filter<i32>,
    /// Selection priority (higher wins the single active race checkpoint slot).
    pub priority: i32,
}

impl DynamicRaceCheckpointSpec {
    /// Creates a race checkpoint spec with default `stream_distance = 200.0` and `Filter::All`.
    pub fn new(cp_type: RaceCheckpointType, pos: Vector3, next_pos: Vector3, size: f32) -> Self {
        Self {
            cp_type,
            pos,
            next_pos,
            size,
            stream_distance: 200.0,
            worlds: Filter::All,
            interiors: Filter::All,
            players: Filter::All,
            priority: 0,
        }
    }

    /// Sets the streaming radius in world units.
    pub fn stream_distance(mut self, distance: f32) -> Self {
        self.stream_distance = distance;
        self
    }

    /// Restricts visibility to specific virtual world(s).
    pub fn worlds(mut self, worlds: impl Into<Filter<i32>>) -> Self {
        self.worlds = worlds.into();
        self
    }

    /// Restricts visibility to specific interior(s).
    pub fn interiors(mut self, interiors: impl Into<Filter<i32>>) -> Self {
        self.interiors = interiors.into();
        self
    }

    /// Restricts visibility to specific player ID(s).
    pub fn players(mut self, players: impl Into<Filter<i32>>) -> Self {
        self.players = players.into();
        self
    }

    /// Sets selection priority (higher wins).
    pub fn priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }
}

#[derive(Clone, Debug)]
pub(crate) struct DynamicRaceCheckpoint {
    pub spec: DynamicRaceCheckpointSpec,
    pub rev: u64,
}

impl DynamicRaceCheckpoint {
    pub fn new(spec: DynamicRaceCheckpointSpec) -> Self {
        Self { spec, rev: 0 }
    }
}

/// Configuration for a streamed pickup (global engine pool).
#[derive(Clone, Debug)]
pub struct DynamicPickupSpec {
    /// GTA pickup model ID.
    pub model_id: i32,
    /// SA-MP pickup behaviour type.
    pub pickup_type: i32,
    /// World position.
    pub pos: Vector3,
    /// Maximum streaming radius from any matching player.
    pub stream_distance: f32,
    /// Virtual world visibility filter.
    pub worlds: Filter<i32>,
    /// Interior visibility filter.
    pub interiors: Filter<i32>,
    /// Per-player visibility filter.
    pub players: Filter<i32>,
    /// Global pool priority (higher wins).
    pub priority: i32,
}

impl DynamicPickupSpec {
    /// Creates a pickup spec with default `stream_distance = 200.0` and `Filter::All`.
    pub fn new(model_id: i32, pickup_type: i32, pos: Vector3) -> Self {
        Self {
            model_id,
            pickup_type,
            pos,
            stream_distance: 200.0,
            worlds: Filter::All,
            interiors: Filter::All,
            players: Filter::All,
            priority: 0,
        }
    }

    /// Sets the streaming radius in world units.
    pub fn stream_distance(mut self, distance: f32) -> Self {
        self.stream_distance = distance;
        self
    }

    /// Restricts visibility to specific virtual world(s).
    pub fn worlds(mut self, worlds: impl Into<Filter<i32>>) -> Self {
        self.worlds = worlds.into();
        self
    }

    /// Restricts visibility to specific interior(s).
    pub fn interiors(mut self, interiors: impl Into<Filter<i32>>) -> Self {
        self.interiors = interiors.into();
        self
    }

    /// Restricts visibility to specific player ID(s).
    pub fn players(mut self, players: impl Into<Filter<i32>>) -> Self {
        self.players = players.into();
        self
    }

    /// Sets global pool priority (higher wins).
    pub fn priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }
}

#[derive(Clone, Debug)]
pub(crate) struct DynamicPickup {
    pub spec: DynamicPickupSpec,
    pub recreate_rev: u64,
}

impl DynamicPickup {
    pub fn new(spec: DynamicPickupSpec) -> Self {
        Self {
            spec,
            recreate_rev: 0,
        }
    }
}

/// Configuration for a streamed actor (global engine pool).
#[derive(Clone, Debug)]
pub struct DynamicActorSpec {
    /// GTA ped skin ID.
    pub skin: i32,
    /// World spawn position.
    pub pos: Vector3,
    /// Facing angle in degrees.
    pub facing_angle: f32,
    /// Whether the actor ignores incoming damage.
    pub invulnerable: bool,
    /// Initial actor health.
    pub health: f32,
    /// Maximum streaming radius from any matching player.
    pub stream_distance: f32,
    /// Virtual world visibility filter.
    pub worlds: Filter<i32>,
    /// Interior visibility filter.
    pub interiors: Filter<i32>,
    /// Per-player visibility filter.
    pub players: Filter<i32>,
    /// Global pool priority (higher wins).
    pub priority: i32,
    /// Optional looping/static animation applied upon spawn.
    pub animation: Option<AnimationData>,
}

impl DynamicActorSpec {
    /// Creates an invulnerable actor spec (`health = 100.0`, `stream_distance = 200.0`).
    pub fn new(skin: i32, pos: Vector3, facing_angle: f32) -> Self {
        Self {
            skin,
            pos,
            facing_angle,
            invulnerable: true,
            health: 100.0,
            stream_distance: 200.0,
            worlds: Filter::All,
            interiors: Filter::All,
            players: Filter::All,
            priority: 0,
            animation: None,
        }
    }

    /// Sets whether the actor is invulnerable.
    pub fn invulnerable(mut self, invulnerable: bool) -> Self {
        self.invulnerable = invulnerable;
        self
    }

    /// Sets initial actor health.
    pub fn health(mut self, health: f32) -> Self {
        self.health = health;
        self
    }

    /// Sets the streaming radius in world units.
    pub fn stream_distance(mut self, distance: f32) -> Self {
        self.stream_distance = distance;
        self
    }

    /// Restricts visibility to specific virtual world(s).
    pub fn worlds(mut self, worlds: impl Into<Filter<i32>>) -> Self {
        self.worlds = worlds.into();
        self
    }

    /// Restricts visibility to specific interior(s).
    pub fn interiors(mut self, interiors: impl Into<Filter<i32>>) -> Self {
        self.interiors = interiors.into();
        self
    }

    /// Restricts visibility to specific player ID(s).
    pub fn players(mut self, players: impl Into<Filter<i32>>) -> Self {
        self.players = players.into();
        self
    }

    /// Sets global pool priority (higher wins).
    pub fn priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }

    /// Sets an initial animation to apply when streamed in.
    pub fn animation(mut self, animation: AnimationData) -> Self {
        self.animation = Some(animation);
        self
    }
}

#[derive(Clone, Debug)]
pub(crate) struct DynamicActor {
    pub spec: DynamicActorSpec,
    pub recreate_rev: u64,
    pub anim_rev: u64,
}

impl DynamicActor {
    pub fn new(spec: DynamicActorSpec) -> Self {
        Self {
            spec,
            recreate_rev: 0,
            anim_rev: 0,
        }
    }
}
