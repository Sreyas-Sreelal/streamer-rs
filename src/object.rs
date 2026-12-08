use std::time::{Duration, Instant};

use omp::objects::{ObjectMaterialSize, ObjectMaterialTextAlign};
use omp::types::colour::Colour;
use omp::types::vector::Vector3;

use crate::arena::Handle;
use crate::filter::Filter;

/// Maximum number of material/text override slots supported per object (`0..16`).
pub const MAX_MATERIAL_SLOTS: i32 = 16;

/// Material or material-text override stored on a dynamic object slot (`0..16`).
#[derive(Clone, Debug, PartialEq)]
pub enum ObjectMaterial {
    /// Texture replacement sourced from a model/TXD pair.
    Texture {
        /// GTA model ID containing the texture.
        model_id: i32,
        /// TXD library name.
        texture_library: String,
        /// Texture name inside the TXD.
        texture_name: String,
        /// Tint colour (ARGB).
        colour: Colour,
    },
    /// Dynamically rendered text surface.
    Text {
        /// Text string to render.
        text: String,
        /// Surface pixel dimensions.
        size: ObjectMaterialSize,
        /// Font family name.
        font_face: String,
        /// Font size in points.
        font_size: i32,
        /// Whether text is rendered bold.
        bold: bool,
        /// Text colour.
        font_colour: Colour,
        /// Background colour (`0x00000000` for transparent).
        background_colour: Colour,
        /// Horizontal text alignment.
        alignment: ObjectMaterialTextAlign,
    },
}

/// Parent attachment target for a dynamic object or area.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AttachmentTarget {
    /// Attached to an engine vehicle ID.
    Vehicle {
        /// Target vehicle ID.
        vehicle_id: i32,
        /// Local position offset from vehicle origin.
        offset: Vector3,
        /// Local rotation offset.
        rot: Vector3,
    },
    /// Attached to a connected player ID.
    Player {
        /// Target player ID.
        player_id: i32,
        /// Local position offset from player origin.
        offset: Vector3,
        /// Local rotation offset.
        rot: Vector3,
    },
    /// Attached to another streamed dynamic object.
    DynamicObject {
        /// Parent dynamic object handle.
        parent_id: DynamicObjectId,
        /// Local position offset from parent object origin.
        offset: Vector3,
        /// Local rotation offset.
        rot: Vector3,
    },
}

/// SA-MP sentinel rotation telling the client not to interpolate rotation during a move.
pub(crate) const NO_ROT_CHANGE: Vector3 = Vector3 {
    x: -1000.0,
    y: -1000.0,
    z: -1000.0,
};

/// Active server-side movement state for a dynamic object.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MoveState {
    pub start_pos: Vector3,
    pub target_pos: Vector3,
    pub start_rot: Vector3,
    pub target_rot: Option<Vector3>,
    pub speed: f32,
    pub started_at: Instant,
    pub duration: Duration,
}

/// Marker type for [`DynamicObjectId`].
pub enum ObjectTag {}

/// Typed generational identifier for a streamed dynamic object.
pub type DynamicObjectId = Handle<ObjectTag>;

/// Configuration used to create and stream a dynamic object.
#[derive(Clone, Debug)]
pub struct DynamicObjectSpec {
    /// GTA object model ID.
    pub model_id: i32,
    /// Initial world position.
    pub pos: Vector3,
    /// Initial Euler rotation in degrees.
    pub rot: Vector3,
    /// Maximum distance from a player at which the object streams in.
    pub stream_distance: f32,
    /// Client draw distance (`0.0` uses model default).
    pub draw_distance: f32,
    /// Virtual world visibility filter.
    pub worlds: Filter<i32>,
    /// Interior visibility filter.
    pub interiors: Filter<i32>,
    /// Per-player visibility filter.
    pub players: Filter<i32>,
    /// Higher-priority items win slots when the player cap is reached.
    pub priority: i32,
    /// Disables client camera collision on this object when streamed in.
    pub no_camera_collision: bool,
}

impl Default for DynamicObjectSpec {
    fn default() -> Self {
        Self {
            model_id: 0,
            pos: Vector3::default(),
            rot: Vector3::default(),
            stream_distance: 300.0,
            draw_distance: 0.0,
            worlds: Filter::All,
            interiors: Filter::All,
            players: Filter::All,
            priority: 0,
            no_camera_collision: false,
        }
    }
}

impl DynamicObjectSpec {
    /// Creates a new dynamic object spec with default stream distance (`300.0`) and `Filter::All`.
    pub fn new(model_id: i32, pos: Vector3, rot: Vector3) -> Self {
        Self {
            model_id,
            pos,
            rot,
            ..Default::default()
        }
    }

    /// Sets the streaming radius in world units.
    pub fn stream_distance(mut self, distance: f32) -> Self {
        self.stream_distance = distance;
        self
    }

    /// Sets the client draw distance (`0.0` for model default).
    pub fn draw_distance(mut self, distance: f32) -> Self {
        self.draw_distance = distance;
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

    /// Disables or enables camera collision when streamed in.
    pub fn no_camera_collision(mut self, enabled: bool) -> Self {
        self.no_camera_collision = enabled;
        self
    }
}

#[derive(Clone, Debug)]
pub(crate) struct DynamicObject {
    pub spec: DynamicObjectSpec,
    pub transform_rev: u64,
    pub recreate_rev: u64,
    pub move_state: Option<MoveState>,
    pub materials: Vec<(i32, ObjectMaterial)>,
    pub attachment: Option<AttachmentTarget>,
}

impl DynamicObject {
    pub fn new(spec: DynamicObjectSpec) -> Self {
        Self {
            spec,
            transform_rev: 0,
            recreate_rev: 0,
            move_state: None,
            materials: Vec::new(),
            attachment: None,
        }
    }

    pub fn set_material(&mut self, index: i32, mat: ObjectMaterial) {
        if let Some((_, existing)) = self.materials.iter_mut().find(|(idx, _)| *idx == index) {
            *existing = mat;
        } else {
            self.materials.push((index, mat));
        }
    }

    pub fn remove_material(&mut self, index: i32) -> bool {
        if let Some(pos) = self.materials.iter().position(|(idx, _)| *idx == index) {
            self.materials.swap_remove(pos);
            true
        } else {
            false
        }
    }

    pub fn get_material(&self, index: i32) -> Option<&ObjectMaterial> {
        self.materials
            .iter()
            .find(|(idx, _)| *idx == index)
            .map(|(_, m)| m)
    }
}
