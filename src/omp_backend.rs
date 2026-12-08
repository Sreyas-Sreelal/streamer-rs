use omp::actors::Actor;
use omp::objects::{ObjectMoveData, PlayerObject};
use omp::pickups::Pickup;
use omp::players::Player;
use omp::textlabels::PlayerTextLabel;
use omp::types::animationdata::AnimationData;
use omp::types::colour::Colour;
use omp::types::vector::Vector3;
use omp::vehicles::Vehicle;

use crate::engine::{PlayerContext, StreamBackend};
use crate::filter::Filter;
use crate::items::{
    DynamicActorSpec, DynamicCheckpointSpec, DynamicMapIconSpec, DynamicPickupSpec,
    DynamicRaceCheckpointSpec, DynamicTextLabelSpec, TextLabelAttachment,
};
use crate::object::{DynamicObjectSpec, ObjectMaterial};

pub(crate) struct OmpBackend;

impl StreamBackend for OmpBackend {
    type PlayerHandle = Player;
    type ObjectHandle = PlayerObject;
    type TextLabelHandle = PlayerTextLabel;
    type PickupHandle = Pickup;
    type ActorHandle = Actor;

    fn player_context(&self, player: Self::PlayerHandle) -> PlayerContext {
        PlayerContext {
            id: player.get_id(),
            pos: player.get_pos(),
            world: player.get_virtual_world(),
            interior: player.get_interior(),
        }
    }

    fn vehicle_pos(&self, vehicle_id: i32) -> Option<Vector3> {
        Vehicle::get_from_id(vehicle_id).map(|v| v.get_pos())
    }

    fn player_pos(&self, player_id: i32) -> Option<Vector3> {
        Player::from_id(player_id).map(|p| p.get_pos())
    }

    fn create_player_object(
        &mut self,
        player: Self::PlayerHandle,
        spec: &DynamicObjectSpec,
    ) -> Option<(Self::ObjectHandle, usize)> {
        let obj =
            player.create_player_object(spec.model_id, spec.pos, spec.rot, spec.draw_distance)?;
        // Key by the underlying IPlayerObject* pointer to avoid omp-gdk's unloaded PlayerObject_GetID.
        let engine_key = obj.get_handle() as usize;
        Some((obj, engine_key))
    }

    fn destroy_player_object(
        &mut self,
        player: Self::PlayerHandle,
        obj: Self::ObjectHandle,
    ) -> bool {
        player.destroy_player_object(obj)
    }

    fn update_player_object_transform(
        &mut self,
        obj: &Self::ObjectHandle,
        pos: Vector3,
        rot: Vector3,
    ) {
        obj.set_player_object_pos(pos);
        obj.set_player_object_rotation(rot);
    }

    fn set_player_object_no_camera_collision(&mut self, obj: &Self::ObjectHandle) {
        obj.set_player_object_no_camera_collision();
    }

    fn move_player_object(
        &mut self,
        obj: &Self::ObjectHandle,
        target_pos: Vector3,
        speed: f32,
        target_rot: Vector3,
    ) {
        obj.move_player_object(ObjectMoveData {
            targetPos: target_pos,
            targetRot: target_rot,
            speed,
        });
    }

    fn stop_player_object(&mut self, obj: &Self::ObjectHandle) {
        obj.stop_player_object();
    }

    fn set_player_object_material(
        &mut self,
        obj: &Self::ObjectHandle,
        index: i32,
        material: &ObjectMaterial,
    ) {
        match material {
            ObjectMaterial::Texture {
                model_id,
                texture_library,
                texture_name,
                colour,
            } => {
                obj.set_player_object_material(
                    index,
                    *model_id,
                    texture_library,
                    texture_name,
                    *colour,
                );
            }
            ObjectMaterial::Text {
                text,
                size,
                font_face,
                font_size,
                bold,
                font_colour,
                background_colour,
                alignment,
            } => {
                obj.set_player_object_material_text(
                    text,
                    index,
                    *size as i32,
                    font_face,
                    *font_size,
                    *bold,
                    *font_colour,
                    *background_colour,
                    *alignment,
                );
            }
        }
    }

    fn attach_player_object_to_vehicle(
        &mut self,
        obj: &Self::ObjectHandle,
        vehicle_id: i32,
        offset: Vector3,
        rot: Vector3,
    ) -> bool {
        let Some(vehicle) = Vehicle::get_from_id(vehicle_id) else {
            return false;
        };
        obj.attach_player_object_to_vehicle(&vehicle, offset, rot)
    }

    fn attach_player_object_to_player(
        &mut self,
        obj: &Self::ObjectHandle,
        player_id: i32,
        offset: Vector3,
        rot: Vector3,
    ) -> bool {
        let Some(target) = Player::from_id(player_id) else {
            return false;
        };
        obj.attach_player_object_to_player(&target, offset, rot)
    }

    fn attach_player_object_to_object(
        &mut self,
        obj: &Self::ObjectHandle,
        parent: &Self::ObjectHandle,
        offset: Vector3,
        rot: Vector3,
    ) -> bool {
        obj.attach_player_object_to_object(parent, offset, rot)
    }

    fn create_player_text_label(
        &mut self,
        player: Self::PlayerHandle,
        spec: &DynamicTextLabelSpec,
    ) -> Option<Self::TextLabelHandle> {
        match spec.attachment {
            None => player.create_player_text_label(
                &spec.text,
                spec.colour,
                spec.pos,
                spec.draw_distance,
                spec.test_los,
            ),
            Some(TextLabelAttachment::Player(target_pid)) => {
                let target = Player::from_id(target_pid)?;
                player.create_player_text_label_on_player(
                    &target,
                    &spec.text,
                    spec.colour,
                    spec.pos,
                    spec.draw_distance,
                    spec.test_los,
                )
            }
            Some(TextLabelAttachment::Vehicle(target_vid)) => {
                let target = Vehicle::get_from_id(target_vid)?;
                player.create_player_text_label_on_vehicle(
                    &target,
                    &spec.text,
                    spec.colour,
                    spec.pos,
                    spec.draw_distance,
                    spec.test_los,
                )
            }
        }
    }

    fn destroy_player_text_label(
        &mut self,
        player: Self::PlayerHandle,
        label: Self::TextLabelHandle,
    ) -> bool {
        player.delete_player_text_label(label)
    }

    fn update_player_text_label(
        &mut self,
        label: &Self::TextLabelHandle,
        colour: Colour,
        text: &str,
    ) {
        label.update_text(colour, text);
    }

    fn set_player_map_icon(
        &mut self,
        player: Self::PlayerHandle,
        slot: i32,
        spec: &DynamicMapIconSpec,
    ) -> bool {
        player.set_map_icon(slot, spec.pos, spec.icon_type, spec.colour, spec.style)
    }

    fn remove_player_map_icon(&mut self, player: Self::PlayerHandle, slot: i32) -> bool {
        player.remove_map_icon(slot)
    }

    fn set_player_checkpoint(
        &mut self,
        player: Self::PlayerHandle,
        spec: &DynamicCheckpointSpec,
    ) -> bool {
        player.set_player_checkpoint(spec.pos, spec.size)
    }

    fn disable_player_checkpoint(&mut self, player: Self::PlayerHandle) -> bool {
        player.disable_player_checkpoint()
    }

    fn set_player_race_checkpoint(
        &mut self,
        player: Self::PlayerHandle,
        spec: &DynamicRaceCheckpointSpec,
    ) -> bool {
        player.set_player_race_checkpoint(spec.cp_type, spec.pos, spec.next_pos, spec.size)
    }

    fn disable_player_race_checkpoint(&mut self, player: Self::PlayerHandle) -> bool {
        player.disable_player_race_checkpoint()
    }

    fn create_pickup(&mut self, spec: &DynamicPickupSpec) -> Option<(Self::PickupHandle, usize)> {
        let world = match spec.worlds {
            Filter::Single(w) => w,
            _ => -1,
        };
        let pickup = Pickup::create(spec.model_id, spec.pickup_type, spec.pos, world)?;
        let key = pickup.get_handle() as usize;
        Some((pickup, key))
    }

    fn destroy_pickup(&mut self, pickup: Self::PickupHandle) -> bool {
        pickup.destroy()
    }

    fn set_pickup_visible_for_player(
        &mut self,
        pickup: &Self::PickupHandle,
        player: Self::PlayerHandle,
        visible: bool,
    ) {
        if visible {
            pickup.show_for_player(&player);
        } else {
            pickup.hide_for_player(&player);
        }
    }

    fn create_actor(&mut self, spec: &DynamicActorSpec) -> Option<(Self::ActorHandle, usize)> {
        let actor = Actor::create_actor(spec.skin, spec.pos, spec.facing_angle)?;
        if let Filter::Single(w) = spec.worlds {
            actor.set_virtual_world(w);
        }
        actor.set_invulnerable(spec.invulnerable);
        actor.set_health(spec.health);
        if let Some(anim) = &spec.animation {
            actor.apply_animation(anim.clone());
        }
        let key = actor.get_handle() as usize;
        Some((actor, key))
    }

    fn destroy_actor(&mut self, actor: Self::ActorHandle) -> bool {
        actor.destroy();
        true
    }

    fn apply_actor_animation(
        &mut self,
        actor: &Self::ActorHandle,
        animation: Option<&AnimationData>,
    ) {
        match animation {
            Some(anim) => {
                actor.apply_animation(anim.clone());
            }
            None => {
                actor.clear_animations();
            }
        }
    }
}
