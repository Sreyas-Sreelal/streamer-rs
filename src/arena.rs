use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::num::NonZeroU32;

/// A typed, generational handle into an internal arena.
pub struct Handle<Tag> {
    index: u32,
    generation: NonZeroU32,
    _marker: PhantomData<fn() -> Tag>,
}

impl<Tag> Copy for Handle<Tag> {}

impl<Tag> Clone for Handle<Tag> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Tag> PartialEq for Handle<Tag> {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.generation == other.generation
    }
}

impl<Tag> Eq for Handle<Tag> {}

impl<Tag> Hash for Handle<Tag> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
        self.generation.hash(state);
    }
}

impl<Tag> Handle<Tag> {
    #[inline]
    pub(crate) fn raw_bits(self) -> u64 {
        ((self.generation.get() as u64) << 32) | (self.index as u64)
    }
}

impl<Tag> fmt::Debug for Handle<Tag> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Handle")
            .field("index", &self.index)
            .field("generation", &self.generation.get())
            .finish()
    }
}

enum SlotState<T> {
    Occupied(T),
    Vacant { next_free: Option<u32> },
}

struct Slot<T> {
    generation: NonZeroU32,
    state: SlotState<T>,
}

/// Generational arena with O(1) free-list slot reuse and ABA protection.
pub struct Arena<Tag, T> {
    slots: Vec<Slot<T>>,
    free_head: Option<u32>,
    len: usize,
    _marker: PhantomData<fn() -> Tag>,
}

impl<Tag, T> Default for Arena<Tag, T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Tag, T> Arena<Tag, T> {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_head: None,
            len: 0,
            _marker: PhantomData,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn insert(&mut self, value: T) -> Handle<Tag> {
        self.len += 1;
        if let Some(index) = self.free_head {
            let slot = &mut self.slots[index as usize];
            let next_free = match slot.state {
                SlotState::Vacant { next_free } => next_free,
                SlotState::Occupied(_) => unreachable!("free list pointed to occupied slot"),
            };
            self.free_head = next_free;
            slot.state = SlotState::Occupied(value);
            return Handle {
                index,
                generation: slot.generation,
                _marker: PhantomData,
            };
        }

        let index = u32::try_from(self.slots.len()).expect("arena capacity overflow");
        let generation = NonZeroU32::MIN;
        self.slots.push(Slot {
            generation,
            state: SlotState::Occupied(value),
        });
        Handle {
            index,
            generation,
            _marker: PhantomData,
        }
    }

    pub fn contains(&self, handle: Handle<Tag>) -> bool {
        self.get(handle).is_some()
    }

    pub(crate) fn contains_raw(&self, raw: u64) -> bool {
        let index = raw as u32;
        let Some(generation) = NonZeroU32::new((raw >> 32) as u32) else {
            return false;
        };
        let Some(slot) = self.slots.get(index as usize) else {
            return false;
        };
        slot.generation == generation && matches!(slot.state, SlotState::Occupied(_))
    }

    pub fn get(&self, handle: Handle<Tag>) -> Option<&T> {
        let slot = self.slots.get(handle.index as usize)?;
        if slot.generation != handle.generation {
            return None;
        }
        match &slot.state {
            SlotState::Occupied(v) => Some(v),
            SlotState::Vacant { .. } => None,
        }
    }

    pub fn get_mut(&mut self, handle: Handle<Tag>) -> Option<&mut T> {
        let slot = self.slots.get_mut(handle.index as usize)?;
        if slot.generation != handle.generation {
            return None;
        }
        match &mut slot.state {
            SlotState::Occupied(v) => Some(v),
            SlotState::Vacant { .. } => None,
        }
    }

    pub fn remove(&mut self, handle: Handle<Tag>) -> Option<T> {
        let slot = self.slots.get_mut(handle.index as usize)?;
        if slot.generation != handle.generation {
            return None;
        }
        if matches!(slot.state, SlotState::Vacant { .. }) {
            return None;
        }

        self.len -= 1;
        // Retire the slot instead of wrapping generation to preserve ABA guarantees.
        let (next_state, retired) = match slot.generation.checked_add(1) {
            Some(next_gen) => {
                slot.generation = next_gen;
                let state = SlotState::Vacant {
                    next_free: self.free_head,
                };
                (state, false)
            }
            None => (SlotState::Vacant { next_free: None }, true),
        };

        let old = std::mem::replace(&mut slot.state, next_state);
        if !retired {
            self.free_head = Some(handle.index);
        }

        match old {
            SlotState::Occupied(v) => Some(v),
            SlotState::Vacant { .. } => unreachable!(),
        }
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub fn iter(&self) -> impl Iterator<Item = (Handle<Tag>, &T)> {
        self.slots.iter().enumerate().filter_map(|(idx, slot)| {
            if let SlotState::Occupied(v) = &slot.state {
                Some((
                    Handle {
                        index: idx as u32,
                        generation: slot.generation,
                        _marker: PhantomData,
                    },
                    v,
                ))
            } else {
                None
            }
        })
    }
}
