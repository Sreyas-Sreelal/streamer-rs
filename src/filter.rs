use std::collections::HashSet;
use std::hash::Hash;

/// Visibility filter that avoids heap allocations for the common `All` and `Single` cases.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Filter<T: Eq + Hash> {
    /// Matches every value.
    #[default]
    All,
    /// Matches a single specific value without heap allocation.
    Single(T),
    /// Matches any value contained in the set.
    Many(HashSet<T>),
}

impl<T: Eq + Hash> Filter<T> {
    /// Returns `true` if `value` passes this filter.
    pub fn matches(&self, value: &T) -> bool {
        match self {
            Self::All => true,
            Self::Single(expected) => expected == value,
            Self::Many(set) => set.contains(value),
        }
    }

    /// Returns `true` when the filter allows all values.
    pub fn is_all(&self) -> bool {
        matches!(self, Self::All)
    }

    /// Restricts the filter to include `value`. If currently `All`, narrows to `Single(value)`.
    pub fn add(&mut self, value: T) {
        let prev = std::mem::take(self);
        *self = match prev {
            Self::All => Self::Single(value),
            Self::Single(existing) if existing == value => Self::Single(existing),
            Self::Single(existing) => {
                let mut set = HashSet::with_capacity(2);
                set.insert(existing);
                set.insert(value);
                Self::Many(set)
            }
            Self::Many(mut set) => {
                set.insert(value);
                Self::Many(set)
            }
        };
    }

    /// Removes `value` from the filter. Removing the last element reverts to `All`.
    pub fn remove(&mut self, value: &T) -> bool {
        match self {
            Self::All => false,
            Self::Single(existing) if existing == value => {
                *self = Self::All;
                true
            }
            Self::Single(_) => false,
            Self::Many(set) => {
                let removed = set.remove(value);
                if removed && set.len() == 1 {
                    let remaining = set.drain().next().expect("len checked as 1");
                    *self = Self::Single(remaining);
                } else if set.is_empty() {
                    *self = Self::All;
                }
                removed
            }
        }
    }
}

impl Filter<i32> {
    /// Pawn-style convenience: negative values map to `Filter::All`.
    pub fn from_samp_id(id: i32) -> Self {
        if id < 0 {
            Self::All
        } else {
            Self::Single(id)
        }
    }
}

impl From<i32> for Filter<i32> {
    fn from(value: i32) -> Self {
        Self::Single(value)
    }
}

impl<T: Eq + Hash, const N: usize> From<[T; N]> for Filter<T> {
    fn from(values: [T; N]) -> Self {
        Self::from(values.into_iter().collect::<Vec<_>>())
    }
}

impl<T: Eq + Hash> From<Option<T>> for Filter<T> {
    fn from(value: Option<T>) -> Self {
        match value {
            Some(v) => Self::Single(v),
            None => Self::All,
        }
    }
}

impl<T: Eq + Hash> From<Vec<T>> for Filter<T> {
    fn from(mut values: Vec<T>) -> Self {
        match values.len() {
            0 => Self::All,
            1 => Self::Single(values.pop().expect("len is 1")),
            _ => {
                let set: HashSet<T> = values.into_iter().collect();
                if set.len() == 1 {
                    Self::Single(set.into_iter().next().expect("len is 1"))
                } else {
                    Self::Many(set)
                }
            }
        }
    }
}

impl<T: Eq + Hash> From<HashSet<T>> for Filter<T> {
    fn from(set: HashSet<T>) -> Self {
        match set.len() {
            0 => Self::All,
            1 => Self::Single(set.into_iter().next().expect("len is 1")),
            _ => Self::Many(set),
        }
    }
}
