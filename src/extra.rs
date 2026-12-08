use std::any::Any;
use std::collections::HashMap;

use crate::dynamic_area::DynamicAreaId;
use crate::items::{
    DynamicActorId, DynamicCheckpointId, DynamicMapIconId, DynamicPickupId,
    DynamicRaceCheckpointId, DynamicTextLabelId,
};
use crate::object::DynamicObjectId;

/// Identifies one of the 8 dynamic streamer item categories.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ItemType {
    /// Dynamic objects ([`DynamicObjectId`]).
    Object = 0,
    /// Dynamic areas ([`DynamicAreaId`]).
    Area = 1,
    /// Dynamic 3D text labels ([`DynamicTextLabelId`]).
    TextLabel = 2,
    /// Dynamic map icons ([`DynamicMapIconId`]).
    MapIcon = 3,
    /// Dynamic checkpoints ([`DynamicCheckpointId`]).
    Checkpoint = 4,
    /// Dynamic race checkpoints ([`DynamicRaceCheckpointId`]).
    RaceCheckpoint = 5,
    /// Dynamic pickups ([`DynamicPickupId`]).
    Pickup = 6,
    /// Dynamic actors ([`DynamicActorId`]).
    Actor = 7,
}

mod sealed {
    pub trait Sealed {
        fn kind_id() -> u8;
        fn raw_bits(self) -> u64;
    }
}

/// Implemented by all dynamic item handle types so custom user data and toggles work uniformly.
pub trait StreamerItemId: Copy + sealed::Sealed {}

macro_rules! impl_item_id {
    ($ty:ty, $kind:expr) => {
        impl sealed::Sealed for $ty {
            #[inline]
            fn kind_id() -> u8 {
                $kind as u8
            }
            #[inline]
            fn raw_bits(self) -> u64 {
                self.raw_bits()
            }
        }
        impl StreamerItemId for $ty {}
    };
}

impl_item_id!(DynamicObjectId, ItemType::Object);
impl_item_id!(DynamicAreaId, ItemType::Area);
impl_item_id!(DynamicTextLabelId, ItemType::TextLabel);
impl_item_id!(DynamicMapIconId, ItemType::MapIcon);
impl_item_id!(DynamicCheckpointId, ItemType::Checkpoint);
impl_item_id!(DynamicRaceCheckpointId, ItemType::RaceCheckpoint);
impl_item_id!(DynamicPickupId, ItemType::Pickup);
impl_item_id!(DynamicActorId, ItemType::Actor);

#[derive(Default)]
pub(crate) struct ExtraStore {
    entries: HashMap<(u8, u64), Box<dyn Any>>,
}

impl ExtraStore {
    pub fn insert_u8<T: 'static>(&mut self, kind: u8, raw: u64, value: T) {
        self.entries.insert((kind, raw), Box::new(value));
    }

    pub fn get<T: 'static>(&self, kind: u8, raw: u64) -> Option<&T> {
        self.entries.get(&(kind, raw))?.downcast_ref::<T>()
    }

    pub fn get_mut<T: 'static>(&mut self, kind: u8, raw: u64) -> Option<&mut T> {
        self.entries.get_mut(&(kind, raw))?.downcast_mut::<T>()
    }

    pub fn remove_raw(&mut self, kind: ItemType, raw: u64) -> Option<Box<dyn Any>> {
        self.entries.remove(&(kind as u8, raw))
    }

    pub fn remove_u8(&mut self, kind: u8, raw: u64) -> Option<Box<dyn Any>> {
        self.entries.remove(&(kind, raw))
    }

    pub fn take<T: 'static>(&mut self, kind: u8, raw: u64) -> Option<T> {
        let boxed = self.entries.remove(&(kind, raw))?;
        match boxed.downcast::<T>() {
            Ok(val) => Some(*val),
            Err(original) => {
                // Restore original value if caller requested the wrong type.
                self.entries.insert((kind, raw), original);
                None
            }
        }
    }
}
