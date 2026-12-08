use omp::objects::ObjectEditResponse;
use omp::players::{BodyPart, Player};
use omp::types::vector::Vector3;

use crate::dynamic_area::DynamicAreaId;
use crate::items::{DynamicActorId, DynamicCheckpointId, DynamicPickupId, DynamicRaceCheckpointId};
use crate::object::DynamicObjectId;

/// Callbacks emitted by the streamer into the user's gamemode.
#[allow(unused_variables)]
pub trait StreamerEvents {
    /// Called once when a moving dynamic object reaches its target position.
    fn on_dynamic_object_moved(&mut self, object: DynamicObjectId) {}

    /// Called when a player enters a dynamic area.
    fn on_player_enter_dynamic_area(&mut self, player: Player, area: DynamicAreaId) {}

    /// Called when a player leaves a dynamic area.
    fn on_player_leave_dynamic_area(&mut self, player: Player, area: DynamicAreaId) {}

    /// Called when a player enters a streamed dynamic checkpoint.
    fn on_player_enter_dynamic_checkpoint(
        &mut self,
        player: Player,
        checkpoint: DynamicCheckpointId,
    ) {
    }

    /// Called when a player leaves a streamed dynamic checkpoint.
    fn on_player_leave_dynamic_checkpoint(
        &mut self,
        player: Player,
        checkpoint: DynamicCheckpointId,
    ) {
    }

    /// Called when a player enters a streamed dynamic race checkpoint.
    fn on_player_enter_dynamic_race_checkpoint(
        &mut self,
        player: Player,
        checkpoint: DynamicRaceCheckpointId,
    ) {
    }

    /// Called when a player leaves a streamed dynamic race checkpoint.
    fn on_player_leave_dynamic_race_checkpoint(
        &mut self,
        player: Player,
        checkpoint: DynamicRaceCheckpointId,
    ) {
    }

    /// Called when a player finishes or cancels editing a streamed dynamic object.
    fn on_player_edit_dynamic_object(
        &mut self,
        player: Player,
        object: DynamicObjectId,
        response: ObjectEditResponse,
        offset: Vector3,
        rotation: Vector3,
    ) {
    }

    /// Called when a player selects a streamed dynamic object.
    fn on_player_select_dynamic_object(
        &mut self,
        player: Player,
        object: DynamicObjectId,
        model: i32,
        position: Vector3,
    ) {
    }

    /// Called when a player picks up a streamed dynamic pickup.
    fn on_player_pick_up_dynamic_pickup(&mut self, player: Player, pickup: DynamicPickupId) {}

    /// Called when a player damages a streamed dynamic actor.
    fn on_player_give_damage_dynamic_actor(
        &mut self,
        player: Player,
        actor: DynamicActorId,
        amount: f32,
        weapon: i32,
        part: BodyPart,
    ) {
    }

    /// Called when a dynamic actor streams in for a player.
    fn on_dynamic_actor_stream_in(&mut self, actor: DynamicActorId, for_player: Player) {}

    /// Called when a dynamic actor streams out for a player.
    fn on_dynamic_actor_stream_out(&mut self, actor: DynamicActorId, for_player: Player) {}
}
