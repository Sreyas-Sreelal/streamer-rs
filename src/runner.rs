use std::cell::RefCell;
use std::rc::{Rc, Weak};
use std::time::Instant;

use omp::actors::Actor;
use omp::events::Events;
use omp::objects::{ObjectEditResponse, PlayerObject};
use omp::pickups::Pickup;
use omp::players::{BodyPart, Player};
use omp::types::network::PeerDisconnectReason;
use omp::types::vector::Vector3;

use crate::engine::{AreaTransition, StreamerCore};
use crate::events::StreamerEvents;
use crate::object::DynamicObjectId;
use crate::omp_backend::OmpBackend;

pub(crate) struct StreamerRunner {
    pub(crate) core: Rc<RefCell<StreamerCore<OmpBackend>>>,
    pub(crate) listener: Option<Weak<RefCell<dyn StreamerEvents>>>,
}

impl StreamerRunner {
    fn resolve_object(&self, player: &Player, object: &PlayerObject) -> Option<DynamicObjectId> {
        self.core
            .borrow()
            .resolve_engine_object(player.get_id(), object.get_handle() as usize)
    }

    fn with_listener(&self, f: impl FnOnce(&mut dyn StreamerEvents)) {
        let Some(weak) = &self.listener else {
            return;
        };
        if let Some(rc) = weak.upgrade() {
            if let Ok(mut guard) = rc.try_borrow_mut() {
                f(&mut *guard);
            }
        }
    }
}

impl Events for StreamerRunner {
    fn on_player_connect(&mut self, player: Player) {
        self.core
            .borrow_mut()
            .on_player_connect(player.get_id(), player);
    }

    fn on_player_disconnect(&mut self, player: Player, _reason: PeerDisconnectReason) {
        self.core.borrow_mut().on_player_disconnect(player.get_id());
    }

    fn on_tick(&mut self, _elapsed: i32) {
        let events = self.core.borrow_mut().tick_at(Instant::now());
        for dyn_id in events.moved_objects {
            self.with_listener(|l| l.on_dynamic_object_moved(dyn_id));
        }
        for transition in events.area_transitions {
            match transition {
                AreaTransition::Leave { player, area } => {
                    self.with_listener(|l| l.on_player_leave_dynamic_area(player, area));
                }
                AreaTransition::Enter { player, area } => {
                    self.with_listener(|l| l.on_player_enter_dynamic_area(player, area));
                }
            }
        }
    }

    fn on_player_enter_checkpoint(&mut self, player: Player) {
        let cp = self
            .core
            .borrow_mut()
            .on_player_checkpoint_state(player.get_id(), true);
        if let Some(cp_id) = cp {
            self.with_listener(|l| l.on_player_enter_dynamic_checkpoint(player, cp_id));
        }
    }

    fn on_player_leave_checkpoint(&mut self, player: Player) {
        let cp = self
            .core
            .borrow_mut()
            .on_player_checkpoint_state(player.get_id(), false);
        if let Some(cp_id) = cp {
            self.with_listener(|l| l.on_player_leave_dynamic_checkpoint(player, cp_id));
        }
    }

    fn on_player_enter_race_checkpoint(&mut self, player: Player) {
        let cp = self
            .core
            .borrow_mut()
            .on_player_race_checkpoint_state(player.get_id(), true);
        if let Some(cp_id) = cp {
            self.with_listener(|l| l.on_player_enter_dynamic_race_checkpoint(player, cp_id));
        }
    }

    fn on_player_leave_race_checkpoint(&mut self, player: Player) {
        let cp = self
            .core
            .borrow_mut()
            .on_player_race_checkpoint_state(player.get_id(), false);
        if let Some(cp_id) = cp {
            self.with_listener(|l| l.on_player_leave_dynamic_race_checkpoint(player, cp_id));
        }
    }

    fn on_player_object_edited(
        &mut self,
        player: Player,
        object: PlayerObject,
        response: ObjectEditResponse,
        offset: Vector3,
        rotation: Vector3,
    ) {
        let Some(dyn_id) = self.resolve_object(&player, &object) else {
            return;
        };
        self.with_listener(|l| {
            l.on_player_edit_dynamic_object(player, dyn_id, response, offset, rotation);
        });
    }

    fn on_player_object_selected(
        &mut self,
        player: Player,
        object: PlayerObject,
        model: i32,
        position: Vector3,
    ) {
        let Some(dyn_id) = self.resolve_object(&player, &object) else {
            return;
        };
        self.with_listener(|l| {
            l.on_player_select_dynamic_object(player, dyn_id, model, position);
        });
    }

    fn on_player_pick_up_pickup(&mut self, player: Player, pickup: Pickup) {
        let dyn_id = self
            .core
            .borrow()
            .resolve_engine_pickup(pickup.get_handle() as usize);
        if let Some(pickup_id) = dyn_id {
            self.with_listener(|l| l.on_player_pick_up_dynamic_pickup(player, pickup_id));
        }
    }

    fn on_player_give_damage_actor(
        &mut self,
        player: Player,
        actor: Actor,
        amount: f32,
        weapon: i32,
        part: BodyPart,
    ) {
        let dyn_id = self
            .core
            .borrow()
            .resolve_engine_actor(actor.get_handle() as usize);
        if let Some(actor_id) = dyn_id {
            self.with_listener(|l| {
                l.on_player_give_damage_dynamic_actor(player, actor_id, amount, weapon, part);
            });
        }
    }

    fn on_actor_stream_in(&mut self, actor: Actor, for_player: Player) {
        let dyn_id = self
            .core
            .borrow()
            .resolve_engine_actor(actor.get_handle() as usize);
        if let Some(actor_id) = dyn_id {
            self.with_listener(|l| l.on_dynamic_actor_stream_in(actor_id, for_player));
        }
    }

    fn on_actor_stream_out(&mut self, actor: Actor, for_player: Player) {
        let dyn_id = self
            .core
            .borrow()
            .resolve_engine_actor(actor.get_handle() as usize);
        if let Some(actor_id) = dyn_id {
            self.with_listener(|l| l.on_dynamic_actor_stream_out(actor_id, for_player));
        }
    }
}
