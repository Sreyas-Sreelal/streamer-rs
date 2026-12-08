use omp::types::vector::{Vector2, Vector3};

use crate::arena::Handle;
use crate::filter::Filter;
use crate::object::AttachmentTarget;

/// Marker type for [`DynamicAreaId`].
pub enum AreaTag {}

/// Typed generational identifier for a dynamic area.
pub type DynamicAreaId = Handle<AreaTag>;

/// Geometric volume for a dynamic area.
#[derive(Clone, Debug, PartialEq)]
pub enum AreaShape {
    /// Infinite-height 2D circle in the XY plane.
    Circle {
        /// Circle centre `(x, y)`.
        center: Vector2,
        /// Circle radius.
        radius: f32,
    },
    /// 2D circle bounded vertically between `min_z` and `max_z`.
    Cylinder {
        /// Cylinder centre `(x, y)`.
        center: Vector2,
        /// Lower Z bound.
        min_z: f32,
        /// Upper Z bound.
        max_z: f32,
        /// Cylinder radius.
        radius: f32,
    },
    /// 3D sphere.
    Sphere {
        /// Sphere centre `(x, y, z)`.
        center: Vector3,
        /// Sphere radius.
        radius: f32,
    },
    /// Infinite-height 2D axis-aligned rectangle in the XY plane.
    Rectangle {
        /// Minimum corner `(min_x, min_y)`.
        min: Vector2,
        /// Maximum corner `(max_x, max_y)`.
        max: Vector2,
    },
    /// 3D axis-aligned cuboid.
    Cuboid {
        /// Minimum corner `(min_x, min_y, min_z)`.
        min: Vector3,
        /// Maximum corner `(max_x, max_y, max_z)`.
        max: Vector3,
    },
    /// 2D or Z-bounded polygon with a cached XY bounding box.
    Polygon {
        /// Ordered polygon vertices.
        points: Vec<Vector2>,
        /// Lower Z bound (`f32::NEG_INFINITY` if unbounded).
        min_z: f32,
        /// Upper Z bound (`f32::INFINITY` if unbounded).
        max_z: f32,
        /// Cached minimum XY bounding corner.
        bbox_min: Vector2,
        /// Cached maximum XY bounding corner.
        bbox_max: Vector2,
    },
}

impl AreaShape {
    /// Constructs a 2D circle.
    pub fn circle(center: Vector2, radius: f32) -> Self {
        Self::Circle { center, radius }
    }

    /// Constructs a Z-bounded cylinder (normalizing `min_z`/`max_z` if swapped).
    pub fn cylinder(center: Vector2, min_z: f32, max_z: f32, radius: f32) -> Self {
        let (min_z, max_z) = ordered_pair(min_z, max_z);
        Self::Cylinder {
            center,
            min_z,
            max_z,
            radius,
        }
    }

    /// Constructs a 3D sphere.
    pub fn sphere(center: Vector3, radius: f32) -> Self {
        Self::Sphere { center, radius }
    }

    /// Constructs a 2D rectangle from any two opposite corners.
    pub fn rectangle(a: Vector2, b: Vector2) -> Self {
        let (min_x, max_x) = ordered_pair(a.x, b.x);
        let (min_y, max_y) = ordered_pair(a.y, b.y);
        Self::Rectangle {
            min: Vector2::new(min_x, min_y),
            max: Vector2::new(max_x, max_y),
        }
    }

    /// Constructs a 3D cuboid from any two opposite corners.
    pub fn cuboid(a: Vector3, b: Vector3) -> Self {
        let (min_x, max_x) = ordered_pair(a.x, b.x);
        let (min_y, max_y) = ordered_pair(a.y, b.y);
        let (min_z, max_z) = ordered_pair(a.z, b.z);
        Self::Cuboid {
            min: Vector3::new(min_x, min_y, min_z),
            max: Vector3::new(max_x, max_y, max_z),
        }
    }

    /// Constructs an unbounded-Z 2D polygon from ordered vertices.
    pub fn polygon(points: Vec<Vector2>) -> Self {
        Self::polygon_3d(points, f32::NEG_INFINITY, f32::INFINITY)
    }

    /// Constructs a Z-bounded polygon from ordered vertices.
    pub fn polygon_3d(points: Vec<Vector2>, min_z: f32, max_z: f32) -> Self {
        let (min_z, max_z) = ordered_pair(min_z, max_z);
        let (bbox_min, bbox_max) = compute_polygon_bbox(&points);
        Self::Polygon {
            points,
            min_z,
            max_z,
            bbox_min,
            bbox_max,
        }
    }

    /// Returns the 2D XY bounding box `(min_x, min_y, max_x, max_y)`.
    pub fn aabb_2d(&self) -> (f32, f32, f32, f32) {
        match self {
            Self::Circle { center, radius } | Self::Cylinder { center, radius, .. } => {
                let r = radius.max(0.0);
                (center.x - r, center.y - r, center.x + r, center.y + r)
            }
            Self::Sphere { center, radius } => {
                let r = radius.max(0.0);
                (center.x - r, center.y - r, center.x + r, center.y + r)
            }
            Self::Rectangle { min, max } => (min.x, min.y, max.x, max.y),
            Self::Cuboid { min, max } => (min.x, min.y, max.x, max.y),
            Self::Polygon {
                bbox_min, bbox_max, ..
            } => (bbox_min.x, bbox_min.y, bbox_max.x, bbox_max.y),
        }
    }

    /// Returns `true` if `point` lies inside this shape.
    pub fn contains(&self, point: Vector3) -> bool {
        match self {
            Self::Circle { center, radius } => {
                *radius > 0.0 && dist_sq_2d(point.x, point.y, center.x, center.y) <= radius * radius
            }
            Self::Cylinder {
                center,
                min_z,
                max_z,
                radius,
            } => {
                *radius > 0.0
                    && point.z >= *min_z
                    && point.z <= *max_z
                    && dist_sq_2d(point.x, point.y, center.x, center.y) <= radius * radius
            }
            Self::Sphere { center, radius } => {
                if *radius <= 0.0 {
                    return false;
                }
                let dx = point.x - center.x;
                let dy = point.y - center.y;
                let dz = point.z - center.z;
                dx * dx + dy * dy + dz * dz <= radius * radius
            }
            Self::Rectangle { min, max } => {
                point.x >= min.x && point.x <= max.x && point.y >= min.y && point.y <= max.y
            }
            Self::Cuboid { min, max } => {
                point.x >= min.x
                    && point.x <= max.x
                    && point.y >= min.y
                    && point.y <= max.y
                    && point.z >= min.z
                    && point.z <= max.z
            }
            Self::Polygon {
                points,
                min_z,
                max_z,
                bbox_min,
                bbox_max,
            } => {
                if points.len() < 3 || point.z < *min_z || point.z > *max_z {
                    return false;
                }
                if point.x < bbox_min.x
                    || point.x > bbox_max.x
                    || point.y < bbox_min.y
                    || point.y > bbox_max.y
                {
                    return false;
                }
                point_in_polygon(point.x, point.y, points)
            }
        }
    }

    /// Returns a reference anchor for relative translation when attached.
    pub(crate) fn anchor_point(&self) -> Vector3 {
        match self {
            Self::Circle { center, .. } => Vector3::new(center.x, center.y, 0.0),
            Self::Cylinder {
                center,
                min_z,
                max_z,
                ..
            } => Vector3::new(center.x, center.y, (*min_z + *max_z) * 0.5),
            Self::Sphere { center, .. } => *center,
            Self::Rectangle { min, max } => {
                Vector3::new((min.x + max.x) * 0.5, (min.y + max.y) * 0.5, 0.0)
            }
            Self::Cuboid { min, max } => Vector3::new(
                (min.x + max.x) * 0.5,
                (min.y + max.y) * 0.5,
                (min.z + max.z) * 0.5,
            ),
            Self::Polygon {
                bbox_min, bbox_max, ..
            } => Vector3::new(
                (bbox_min.x + bbox_max.x) * 0.5,
                (bbox_min.y + bbox_max.y) * 0.5,
                0.0,
            ),
        }
    }

    /// Produces a copy of `self` moved so its anchor rests at `new_anchor`.
    pub(crate) fn reanchored_at(&self, new_anchor: Vector3) -> Self {
        let old = self.anchor_point();
        let dx = new_anchor.x - old.x;
        let dy = new_anchor.y - old.y;
        let dz = new_anchor.z - old.z;
        match self {
            Self::Circle { radius, .. } => Self::Circle {
                center: Vector2::new(new_anchor.x, new_anchor.y),
                radius: *radius,
            },
            Self::Cylinder {
                min_z,
                max_z,
                radius,
                ..
            } => Self::Cylinder {
                center: Vector2::new(new_anchor.x, new_anchor.y),
                min_z: min_z + dz,
                max_z: max_z + dz,
                radius: *radius,
            },
            Self::Sphere { radius, .. } => Self::Sphere {
                center: new_anchor,
                radius: *radius,
            },
            Self::Rectangle { min, max } => Self::Rectangle {
                min: Vector2::new(min.x + dx, min.y + dy),
                max: Vector2::new(max.x + dx, max.y + dy),
            },
            Self::Cuboid { min, max } => Self::Cuboid {
                min: Vector3::new(min.x + dx, min.y + dy, min.z + dz),
                max: Vector3::new(max.x + dx, max.y + dy, max.z + dz),
            },
            Self::Polygon {
                points,
                min_z,
                max_z,
                bbox_min,
                bbox_max,
            } => Self::Polygon {
                points: points
                    .iter()
                    .map(|p| Vector2::new(p.x + dx, p.y + dy))
                    .collect(),
                min_z: if min_z.is_finite() {
                    min_z + dz
                } else {
                    *min_z
                },
                max_z: if max_z.is_finite() {
                    max_z + dz
                } else {
                    *max_z
                },
                bbox_min: Vector2::new(bbox_min.x + dx, bbox_min.y + dy),
                bbox_max: Vector2::new(bbox_max.x + dx, bbox_max.y + dy),
            },
        }
    }
}

/// Configuration for creating a dynamic area.
#[derive(Clone, Debug)]
pub struct DynamicAreaSpec {
    /// Area geometry.
    pub shape: AreaShape,
    /// Virtual world visibility filter.
    pub worlds: Filter<i32>,
    /// Interior visibility filter.
    pub interiors: Filter<i32>,
    /// Per-player visibility filter.
    pub players: Filter<i32>,
    /// Callback ordering priority (higher fires first).
    pub priority: i32,
}

impl DynamicAreaSpec {
    /// Creates a new dynamic area spec matching all worlds, interiors, and players.
    pub fn new(shape: AreaShape) -> Self {
        Self {
            shape,
            worlds: Filter::All,
            interiors: Filter::All,
            players: Filter::All,
            priority: 0,
        }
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

    /// Sets enter/leave callback ordering priority.
    pub fn priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }
}

#[derive(Clone, Debug)]
pub(crate) struct DynamicArea {
    pub spec: DynamicAreaSpec,
    pub base_shape: Option<AreaShape>,
    pub attachment: Option<AttachmentTarget>,
}

impl DynamicArea {
    pub fn new(spec: DynamicAreaSpec) -> Self {
        Self {
            spec,
            base_shape: None,
            attachment: None,
        }
    }
}

#[inline]
fn ordered_pair(a: f32, b: f32) -> (f32, f32) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

#[inline]
fn dist_sq_2d(ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let dx = ax - bx;
    let dy = ay - by;
    dx * dx + dy * dy
}

fn compute_polygon_bbox(points: &[Vector2]) -> (Vector2, Vector2) {
    if points.is_empty() {
        return (Vector2::default(), Vector2::default());
    }
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in points {
        min_x = min_x.min(p.x);
        min_y = min_y.min(p.y);
        max_x = max_x.max(p.x);
        max_y = max_y.max(p.y);
    }
    (Vector2::new(min_x, min_y), Vector2::new(max_x, max_y))
}

fn point_in_polygon(x: f32, y: f32, points: &[Vector2]) -> bool {
    let mut inside = false;
    let mut j = points.len() - 1;
    for i in 0..points.len() {
        let pi = points[i];
        let pj = points[j];
        if (pi.y > y) != (pj.y > y) {
            let intersect_x = (pj.x - pi.x) * (y - pi.y) / (pj.y - pi.y) + pi.x;
            if x < intersect_x {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}
