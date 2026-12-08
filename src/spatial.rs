use std::collections::HashMap;
use std::hash::Hash;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Location {
    Cell((i32, i32)),
    Global,
}

/// 2D uniform spatial hash grid with a dedicated bucket for oversized-radius items.
///
/// Items whose `radius <= large_radius_threshold` live in a single `(cx, cy)` cell.
/// Items exceeding `large_radius_threshold` live in `global` so normal queries keep a small stencil.
pub struct SpatialGrid2D<K: Copy + Eq + Hash> {
    inv_cell_size: f32,
    large_radius_threshold: f32,
    max_grid_radius: f32,
    cells: HashMap<(i32, i32), Vec<K>>,
    global: Vec<K>,
    locations: HashMap<K, (Location, f32)>,
}

impl<K: Copy + Eq + Hash> SpatialGrid2D<K> {
    pub fn new(cell_size: f32, large_radius_threshold: f32) -> Self {
        assert!(cell_size > 0.0, "cell_size must be positive");
        assert!(
            large_radius_threshold >= 0.0,
            "large_radius_threshold must be non-negative"
        );
        Self {
            inv_cell_size: 1.0 / cell_size,
            large_radius_threshold,
            max_grid_radius: 0.0,
            cells: HashMap::new(),
            global: Vec::new(),
            locations: HashMap::new(),
        }
    }

    #[inline]
    fn cell_coords(&self, x: f32, y: f32) -> (i32, i32) {
        (
            (x * self.inv_cell_size).floor() as i32,
            (y * self.inv_cell_size).floor() as i32,
        )
    }

    #[inline]
    fn target_location(&self, x: f32, y: f32, radius: f32) -> Location {
        if !x.is_finite()
            || !y.is_finite()
            || !radius.is_finite()
            || radius > self.large_radius_threshold
        {
            Location::Global
        } else {
            Location::Cell(self.cell_coords(x, y))
        }
    }

    pub fn insert(&mut self, key: K, x: f32, y: f32, radius: f32) {
        if self.locations.contains_key(&key) {
            self.update(key, x, y, radius);
            return;
        }

        let loc = self.target_location(x, y, radius);
        match loc {
            Location::Cell(coords) => {
                self.cells.entry(coords).or_default().push(key);
                if radius > self.max_grid_radius {
                    self.max_grid_radius = radius;
                }
            }
            Location::Global => {
                self.global.push(key);
            }
        }
        self.locations.insert(key, (loc, radius));
    }

    pub fn remove(&mut self, key: K) -> bool {
        let Some((loc, old_radius)) = self.locations.remove(&key) else {
            return false;
        };
        self.remove_from_bucket(key, loc);
        if matches!(loc, Location::Cell(_)) && old_radius >= self.max_grid_radius {
            self.recompute_max_grid_radius();
        }
        true
    }

    pub fn update(&mut self, key: K, x: f32, y: f32, radius: f32) {
        let new_loc = self.target_location(x, y, radius);
        let Some(&(old_loc, old_radius)) = self.locations.get(&key) else {
            self.insert(key, x, y, radius);
            return;
        };

        if old_loc != new_loc {
            self.remove_from_bucket(key, old_loc);
            match new_loc {
                Location::Cell(coords) => {
                    self.cells.entry(coords).or_default().push(key);
                }
                Location::Global => {
                    self.global.push(key);
                }
            }
        }

        self.locations.insert(key, (new_loc, radius));
        if matches!(new_loc, Location::Cell(_)) && radius > self.max_grid_radius {
            self.max_grid_radius = radius;
        } else if matches!(old_loc, Location::Cell(_))
            && old_radius >= self.max_grid_radius
            && radius < old_radius
        {
            self.recompute_max_grid_radius();
        }
    }

    /// Appends all candidate keys that could intersect `(x, y)` given their stored radius.
    pub fn query_point(&self, x: f32, y: f32, out: &mut Vec<K>) {
        out.extend_from_slice(&self.global);
        if !x.is_finite() || !y.is_finite() || self.cells.is_empty() {
            return;
        }

        let r = self.max_grid_radius.min(self.large_radius_threshold);
        let (min_cx, min_cy) = self.cell_coords(x - r, y - r);
        let (max_cx, max_cy) = self.cell_coords(x + r, y + r);

        for cx in min_cx..=max_cx {
            for cy in min_cy..=max_cy {
                if let Some(bucket) = self.cells.get(&(cx, cy)) {
                    out.extend_from_slice(bucket);
                }
            }
        }
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.locations.len()
    }

    fn remove_from_bucket(&mut self, key: K, loc: Location) {
        match loc {
            Location::Cell(coords) => {
                if let Some(bucket) = self.cells.get_mut(&coords) {
                    if let Some(pos) = bucket.iter().position(|&k| k == key) {
                        bucket.swap_remove(pos);
                    }
                    if bucket.is_empty() {
                        self.cells.remove(&coords);
                    }
                }
            }
            Location::Global => {
                if let Some(pos) = self.global.iter().position(|&k| k == key) {
                    self.global.swap_remove(pos);
                }
            }
        }
    }

    fn recompute_max_grid_radius(&mut self) {
        self.max_grid_radius = self
            .locations
            .values()
            .filter_map(|&(loc, r)| matches!(loc, Location::Cell(_)).then_some(r))
            .fold(0.0_f32, f32::max);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AabbLocation {
    Cells {
        min_cx: i32,
        min_cy: i32,
        max_cx: i32,
        max_cy: i32,
    },
    Global,
}

/// 2D spatial hash for axis-aligned bounding boxes (used by `DynamicArea`).
///
/// Boxes spanning at most `max_cells_per_axis` in each dimension are inserted into every
/// covered cell so `query_point` only inspects a single cell plus `global`.
pub struct SpatialAabbGrid2D<K: Copy + Eq + Hash> {
    inv_cell_size: f32,
    max_cells_per_axis: i32,
    cells: HashMap<(i32, i32), Vec<K>>,
    global: Vec<K>,
    locations: HashMap<K, AabbLocation>,
}

impl<K: Copy + Eq + Hash> SpatialAabbGrid2D<K> {
    pub fn new(cell_size: f32, max_cells_per_axis: i32) -> Self {
        assert!(cell_size > 0.0, "cell_size must be positive");
        assert!(
            max_cells_per_axis >= 1,
            "max_cells_per_axis must be at least 1"
        );
        Self {
            inv_cell_size: 1.0 / cell_size,
            max_cells_per_axis,
            cells: HashMap::new(),
            global: Vec::new(),
            locations: HashMap::new(),
        }
    }

    #[inline]
    fn cell_coord(&self, v: f32) -> i32 {
        (v * self.inv_cell_size).floor() as i32
    }

    fn target_location(&self, min_x: f32, min_y: f32, max_x: f32, max_y: f32) -> AabbLocation {
        if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
            return AabbLocation::Global;
        }
        let min_cx = self.cell_coord(min_x);
        let min_cy = self.cell_coord(min_y);
        let max_cx = self.cell_coord(max_x);
        let max_cy = self.cell_coord(max_y);

        let span_x = max_cx.saturating_sub(min_cx).saturating_add(1);
        let span_y = max_cy.saturating_sub(min_cy).saturating_add(1);
        if span_x <= self.max_cells_per_axis && span_y <= self.max_cells_per_axis {
            AabbLocation::Cells {
                min_cx,
                min_cy,
                max_cx,
                max_cy,
            }
        } else {
            AabbLocation::Global
        }
    }

    pub fn insert(&mut self, key: K, min_x: f32, min_y: f32, max_x: f32, max_y: f32) {
        if self.locations.contains_key(&key) {
            self.update(key, min_x, min_y, max_x, max_y);
            return;
        }
        let loc = self.target_location(min_x, min_y, max_x, max_y);
        self.insert_at(key, loc);
        self.locations.insert(key, loc);
    }

    pub fn update(&mut self, key: K, min_x: f32, min_y: f32, max_x: f32, max_y: f32) {
        let new_loc = self.target_location(min_x, min_y, max_x, max_y);
        let Some(&old_loc) = self.locations.get(&key) else {
            self.insert_at(key, new_loc);
            self.locations.insert(key, new_loc);
            return;
        };
        if old_loc != new_loc {
            self.remove_at(key, old_loc);
            self.insert_at(key, new_loc);
            self.locations.insert(key, new_loc);
        }
    }

    pub fn remove(&mut self, key: K) -> bool {
        let Some(loc) = self.locations.remove(&key) else {
            return false;
        };
        self.remove_at(key, loc);
        true
    }

    /// Appends every candidate AABB key that may contain `(x, y)` with zero duplicates.
    pub fn query_point(&self, x: f32, y: f32, out: &mut Vec<K>) {
        out.extend_from_slice(&self.global);
        if !x.is_finite() || !y.is_finite() || self.cells.is_empty() {
            return;
        }
        let cx = self.cell_coord(x);
        let cy = self.cell_coord(y);
        if let Some(bucket) = self.cells.get(&(cx, cy)) {
            out.extend_from_slice(bucket);
        }
    }

    fn insert_at(&mut self, key: K, loc: AabbLocation) {
        match loc {
            AabbLocation::Cells {
                min_cx,
                min_cy,
                max_cx,
                max_cy,
            } => {
                for cx in min_cx..=max_cx {
                    for cy in min_cy..=max_cy {
                        self.cells.entry((cx, cy)).or_default().push(key);
                    }
                }
            }
            AabbLocation::Global => {
                self.global.push(key);
            }
        }
    }

    fn remove_at(&mut self, key: K, loc: AabbLocation) {
        match loc {
            AabbLocation::Cells {
                min_cx,
                min_cy,
                max_cx,
                max_cy,
            } => {
                for cx in min_cx..=max_cx {
                    for cy in min_cy..=max_cy {
                        if let Some(bucket) = self.cells.get_mut(&(cx, cy)) {
                            if let Some(pos) = bucket.iter().position(|&k| k == key) {
                                bucket.swap_remove(pos);
                            }
                            if bucket.is_empty() {
                                self.cells.remove(&(cx, cy));
                            }
                        }
                    }
                }
            }
            AabbLocation::Global => {
                if let Some(pos) = self.global.iter().position(|&k| k == key) {
                    self.global.swap_remove(pos);
                }
            }
        }
    }
}
