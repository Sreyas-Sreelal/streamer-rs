use std::collections::HashMap;

use omp::{
    classes::Class,
    core::{Log, SetGameModeText},
    events::Events,
    main,
    objects::{ObjectEditResponse, ObjectMaterialSize, ObjectMaterialTextAlign},
    players::Player,
    register,
    types::{
        colour::Colour,
        vector::{Vector2, Vector3},
    },
};
use omp_streamer::{
    AreaShape, DynamicActorId, DynamicActorSpec, DynamicAreaId, DynamicAreaSpec,
    DynamicCheckpointId, DynamicCheckpointSpec, DynamicMapIconSpec, DynamicObjectId,
    DynamicObjectSpec, DynamicPickupId, DynamicPickupSpec, DynamicTextLabelSpec, ItemType,
    Streamer, StreamerEvents,
};

const WHITE_RGBA: u32 = 0xFFFFFFFF;
const GREEN_RGBA: u32 = 0x66FF66FF;
const YELLOW_RGBA: u32 = 0xFFFF66FF;

struct BasicGameMode {
    streamer: Option<Streamer>,
    last_spawned: HashMap<i32, DynamicObjectId>,
    shuttle_obj: Option<DynamicObjectId>,
    shuttle_up: bool,
    pershing_zone: Option<DynamicAreaId>,
    pershing_cp: Option<DynamicCheckpointId>,
    pershing_pickup: Option<DynamicPickupId>,
    pershing_actor: Option<DynamicActorId>,
}

impl BasicGameMode {
    fn new() -> Self {
        Self {
            streamer: None,
            last_spawned: HashMap::new(),
            shuttle_obj: None,
            shuttle_up: false,
            pershing_zone: None,
            pershing_cp: None,
            pershing_pickup: None,
            pershing_actor: None,
        }
    }

    fn streamer(&self) -> &Streamer {
        self.streamer
            .as_ref()
            .expect("streamer initialized in game_main")
    }

    fn seed_world_objects(&mut self) {
        let streamer = self.streamer().clone();

        // Spawn a ring of street lamps around Pershing Square.
        for i in 0..8 {
            let angle = (i as f32) * std::f32::consts::TAU / 8.0;
            let pos = Vector3::new(
                1481.0 + angle.cos() * 15.0,
                -1740.0 + angle.sin() * 15.0,
                13.5,
            );
            streamer.create_dynamic_object(
                DynamicObjectSpec::new(1226, pos, Vector3::new(0.0, 0.0, angle.to_degrees()))
                    .stream_distance(250.0)
                    .worlds(0)
                    .interiors(0),
            );
        }

        // Spawn a welcome sign with material text near Pershing Square.
        let sign = streamer.create_dynamic_object(
            DynamicObjectSpec::new(
                19477,
                Vector3::new(1485.0, -1740.0, 14.5),
                Vector3::new(0.0, 0.0, 90.0),
            )
            .stream_distance(250.0)
            .worlds(0)
            .interiors(0),
        );
        streamer.set_dynamic_object_material_text(
            sign,
            0,
            "streamer-rs\nPershing Square",
            ObjectMaterialSize::Size256x128,
            "Arial",
            28,
            true,
            Colour::from_rgba(0xFFFFFFFF),
            Colour::from_rgba(0x1E293BFF),
            ObjectMaterialTextAlign::Center,
        );

        // Spawn a moving platform in Pershing Square that ping-pongs vertically.
        let shuttle = streamer.create_dynamic_object(
            DynamicObjectSpec::new(
                1685,
                Vector3::new(1481.0, -1732.0, 14.0),
                Vector3::default(),
            )
            .stream_distance(250.0)
            .worlds(0)
            .interiors(0),
        );
        streamer.move_dynamic_object(shuttle, Vector3::new(1481.0, -1732.0, 22.0), 2.0, None);
        self.shuttle_obj = Some(shuttle);
        self.shuttle_up = true;

        // Create a circular dynamic area covering the Pershing Square lamp ring.
        let zone = streamer.create_dynamic_area(
            DynamicAreaSpec::new(AreaShape::circle(Vector2::new(1481.0, -1740.0), 18.0))
                .worlds(0)
                .interiors(0),
        );
        self.pershing_zone = Some(zone);

        // Streamed 3D text label, map icon, and checkpoint in Pershing Square.
        streamer.create_dynamic_text_label(
            DynamicTextLabelSpec::new(
                "Pershing Square\n(streamer-rs)",
                Colour::from_rgba(0x38BDF8FF),
                Vector3::new(1481.0, -1732.0, 15.5),
                40.0,
            )
            .stream_distance(250.0)
            .worlds(0)
            .interiors(0),
        );

        streamer.create_dynamic_map_icon(
            DynamicMapIconSpec::new(
                Vector3::new(1481.0, -1740.0, 14.0),
                19,
                Colour::from_rgba(0xFFFFFFFF),
            )
            .stream_distance(300.0)
            .worlds(0)
            .interiors(0),
        );

        let cp = streamer.create_dynamic_checkpoint(
            DynamicCheckpointSpec::new(Vector3::new(1476.0, -1740.0, 13.5), 2.5)
                .stream_distance(200.0)
                .worlds(0)
                .interiors(0),
        );
        self.pershing_cp = Some(cp);

        // Streamed pickup (info icon) and actor (security guard) in Pershing Square.
        let pickup = streamer.create_dynamic_pickup(
            DynamicPickupSpec::new(1239, 1, Vector3::new(1486.0, -1740.0, 13.5))
                .stream_distance(200.0)
                .worlds(0)
                .interiors(0),
        );
        self.pershing_pickup = Some(pickup);

        let actor = streamer.create_dynamic_actor(
            DynamicActorSpec::new(71, Vector3::new(1483.0, -1732.0, 13.5), 180.0)
                .stream_distance(200.0)
                .worlds(0)
                .interiors(0),
        );
        self.pershing_actor = Some(actor);

        // Remote sky platform in virtual world 5 for testing `update_for_player_at` (`/tpfar`).
        for dx in [-3.0_f32, 0.0, 3.0] {
            for dy in [-3.0_f32, 0.0, 3.0] {
                streamer.create_dynamic_object(
                    DynamicObjectSpec::new(
                        1685,
                        Vector3::new(3000.0 + dx, 3000.0 + dy, 120.0),
                        Vector3::default(),
                    )
                    .stream_distance(250.0)
                    .worlds(5)
                    .interiors(0),
                );
            }
        }
        streamer.create_dynamic_text_label(
            DynamicTextLabelSpec::new(
                "Sky Platform (World 5)\nPre-streamed via update_for_player_at",
                Colour::from_rgba(0x38BDF8FF),
                Vector3::new(3000.0, 3000.0, 123.0),
                40.0,
            )
            .stream_distance(200.0)
            .worlds(5)
            .interiors(0),
        );
        streamer.create_dynamic_pickup(
            DynamicPickupSpec::new(1239, 1, Vector3::new(3002.0, 3000.0, 122.0))
                .stream_distance(200.0)
                .worlds(5)
                .interiors(0),
        );
    }
}

impl StreamerEvents for BasicGameMode {
    fn on_player_pick_up_dynamic_pickup(&mut self, player: Player, pickup: DynamicPickupId) {
        if self.pershing_pickup == Some(pickup) {
            player.send_client_message(
                Colour::from_rgba(GREEN_RGBA),
                "Picked up the Pershing Square info pickup.",
            );
        }
    }

    fn on_dynamic_actor_stream_in(&mut self, actor: DynamicActorId, for_player: Player) {
        if self.pershing_actor == Some(actor) {
            for_player.send_client_message(
                Colour::from_rgba(WHITE_RGBA),
                "Pershing Square actor streamed in for you.",
            );
        }
    }
    fn on_player_enter_dynamic_checkpoint(
        &mut self,
        player: Player,
        checkpoint: DynamicCheckpointId,
    ) {
        if self.pershing_cp == Some(checkpoint) {
            player.send_client_message(
                Colour::from_rgba(GREEN_RGBA),
                "Entered Pershing Square dynamic checkpoint.",
            );
        }
    }

    fn on_player_leave_dynamic_checkpoint(
        &mut self,
        player: Player,
        checkpoint: DynamicCheckpointId,
    ) {
        if self.pershing_cp == Some(checkpoint) {
            player.send_client_message(
                Colour::from_rgba(YELLOW_RGBA),
                "Left Pershing Square dynamic checkpoint.",
            );
        }
    }
    fn on_player_enter_dynamic_area(&mut self, player: Player, area: DynamicAreaId) {
        if self.pershing_zone == Some(area) {
            player.send_client_message(
                Colour::from_rgba(GREEN_RGBA),
                "Entered Pershing Square dynamic area.",
            );
        }
    }

    fn on_player_leave_dynamic_area(&mut self, player: Player, area: DynamicAreaId) {
        if self.pershing_zone == Some(area) {
            player.send_client_message(
                Colour::from_rgba(YELLOW_RGBA),
                "Left Pershing Square dynamic area.",
            );
        }
    }
    fn on_dynamic_object_moved(&mut self, object: DynamicObjectId) {
        if self.shuttle_obj == Some(object) {
            self.shuttle_up = !self.shuttle_up;
            let target_z = if self.shuttle_up { 22.0 } else { 14.0 };
            self.streamer().move_dynamic_object(
                object,
                Vector3::new(1481.0, -1732.0, target_z),
                2.0,
                None,
            );
            return;
        }
        Log(&format!("Dynamic object {:?} finished moving.", object));
    }

    fn on_player_edit_dynamic_object(
        &mut self,
        player: Player,
        object: DynamicObjectId,
        response: ObjectEditResponse,
        offset: Vector3,
        rotation: Vector3,
    ) {
        if matches!(response, ObjectEditResponse::Final) {
            self.streamer().set_dynamic_object_pos(object, offset);
            self.streamer().set_dynamic_object_rot(object, rotation);
            player.send_client_message(
                Colour::from_rgba(GREEN_RGBA),
                "Saved dynamic object transform.",
            );
        } else if matches!(response, ObjectEditResponse::Cancel) {
            player.send_client_message(Colour::from_rgba(YELLOW_RGBA), "Cancelled object edit.");
        }
    }
}

impl Events for BasicGameMode {
    fn on_player_connect(&mut self, player: Player) {
        player.send_client_message(
            Colour::from_rgba(WHITE_RGBA),
            "Commands: /spawnobj, /moveobj, /stopobj, /attachme, /editobj, /delobj, /streamcount",
        );
        player.send_client_message(
            Colour::from_rgba(WHITE_RGBA),
            "More: /tp, /tpfar, /togglecp, /togglepickup, /toggleobjs",
        );
    }

    fn on_player_command_text(&mut self, player: Player, message: String) -> bool {
        let pid = player.get_id();
        match message.as_str() {
            "/spawnobj" => {
                let mut pos = player.get_pos();
                pos.x += 2.0;
                let id = self.streamer().create_dynamic_object(
                    DynamicObjectSpec::new(1337, pos, Vector3::default())
                        .stream_distance(200.0)
                        .worlds(player.get_virtual_world())
                        .interiors(player.get_interior())
                        .priority(5),
                );
                self.last_spawned.insert(pid, id);
                self.streamer().update_for_player(player);
                player.send_client_message(
                    Colour::from_rgba(GREEN_RGBA),
                    "Spawned and streamed dynamic object.",
                );
                true
            }
            "/moveobj" => {
                if let Some(&id) = self.last_spawned.get(&pid) {
                    if let Some(mut pos) = self.streamer().get_dynamic_object_pos(id) {
                        pos.z += 10.0;
                        if let Some(dur) = self.streamer().move_dynamic_object(id, pos, 2.5, None) {
                            player.send_client_message(
                                Colour::from_rgba(GREEN_RGBA),
                                &format!("Moving object up for {:.1}s.", dur.as_secs_f32()),
                            );
                        }
                    }
                } else {
                    player.send_client_message(
                        Colour::from_rgba(YELLOW_RGBA),
                        "Run /spawnobj first.",
                    );
                }
                true
            }
            "/stopobj" => {
                if let Some(&id) = self.last_spawned.get(&pid) {
                    if self.streamer().stop_dynamic_object(id) {
                        player.send_client_message(
                            Colour::from_rgba(GREEN_RGBA),
                            "Stopped moving object.",
                        );
                    } else {
                        player.send_client_message(
                            Colour::from_rgba(YELLOW_RGBA),
                            "Object is not moving.",
                        );
                    }
                } else {
                    player.send_client_message(
                        Colour::from_rgba(YELLOW_RGBA),
                        "Run /spawnobj first.",
                    );
                }
                true
            }
            "/attachme" => {
                if let Some(&id) = self.last_spawned.get(&pid) {
                    if self.streamer().attach_dynamic_object_to_player(
                        id,
                        &player,
                        Vector3::new(0.0, 0.0, 1.2),
                        Vector3::default(),
                    ) {
                        player.send_client_message(
                            Colour::from_rgba(GREEN_RGBA),
                            "Attached your last spawned object above your head.",
                        );
                    }
                } else {
                    player.send_client_message(
                        Colour::from_rgba(YELLOW_RGBA),
                        "Run /spawnobj first.",
                    );
                }
                true
            }
            "/editobj" => {
                if let Some(&id) = self.last_spawned.get(&pid) {
                    if self.streamer().edit_dynamic_object(&player, id) {
                        player.send_client_message(
                            Colour::from_rgba(WHITE_RGBA),
                            "Editing last spawned object.",
                        );
                    } else {
                        player.send_client_message(
                            Colour::from_rgba(YELLOW_RGBA),
                            "Object is not currently streamed.",
                        );
                    }
                } else {
                    player.send_client_message(
                        Colour::from_rgba(YELLOW_RGBA),
                        "Run /spawnobj first.",
                    );
                }
                true
            }
            "/delobj" => {
                if let Some(id) = self.last_spawned.remove(&pid) {
                    self.streamer().destroy_dynamic_object(id);
                    player.send_client_message(
                        Colour::from_rgba(GREEN_RGBA),
                        "Destroyed dynamic object.",
                    );
                } else {
                    player.send_client_message(
                        Colour::from_rgba(YELLOW_RGBA),
                        "No spawned object to delete.",
                    );
                }
                true
            }
            "/streamcount" => {
                let streamed = self.streamer().streamed_object_count_for(&player);
                let total = self.streamer().dynamic_object_count();
                player.send_client_message(
                    Colour::from_rgba(WHITE_RGBA),
                    &format!("Streamed for you: {streamed} | Total in world: {total}"),
                );
                true
            }
            "/tp" => {
                let dest = Vector3::new(1481.0, -1740.0, 14.0);
                player.set_virtual_world(0);
                player.set_pos(dest);
                self.streamer()
                    .update_for_player_at(player, dest, Some(0), None);
                player.send_client_message(
                    Colour::from_rgba(WHITE_RGBA),
                    "Teleported to Pershing Square (world 0, pre-streamed).",
                );
                true
            }
            "/tpfar" => {
                let dest = Vector3::new(3000.0, 3000.0, 122.5);
                player.set_virtual_world(5);
                player.set_pos(dest);
                self.streamer()
                    .update_for_player_at(player, dest, Some(5), None);
                player.send_client_message(
                    Colour::from_rgba(GREEN_RGBA),
                    "Pre-streamed & teleported to Sky Platform (world 5). Use /tp to return.",
                );
                true
            }
            "/togglecp" => {
                if let Some(cp) = self.pershing_cp {
                    let current = self.streamer().is_item_toggled(&player, cp).unwrap_or(true);
                    let next = !current;
                    self.streamer().toggle_item(&player, cp, next);
                    self.streamer().update_for_player(player);
                    player.send_client_message(
                        Colour::from_rgba(if next { GREEN_RGBA } else { YELLOW_RGBA }),
                        &format!(
                            "Pershing checkpoint is now {} for you.",
                            if next { "SHOWN" } else { "HIDDEN" }
                        ),
                    );
                }
                true
            }
            "/togglepickup" => {
                if let Some(pickup) = self.pershing_pickup {
                    let current = self
                        .streamer()
                        .is_item_toggled(&player, pickup)
                        .unwrap_or(true);
                    let next = !current;
                    self.streamer().toggle_item(&player, pickup, next);
                    self.streamer().update_for_player(player);
                    player.send_client_message(
                        Colour::from_rgba(if next { GREEN_RGBA } else { YELLOW_RGBA }),
                        &format!(
                            "Pershing pickup is now {} for you.",
                            if next { "SHOWN" } else { "HIDDEN" }
                        ),
                    );
                }
                true
            }
            "/toggleobjs" => {
                let current = self
                    .streamer()
                    .is_all_items_toggled(&player, ItemType::Object)
                    .unwrap_or(true);
                let next = !current;
                self.streamer()
                    .toggle_all_items(&player, ItemType::Object, next);
                self.streamer().update_for_player(player);
                player.send_client_message(
                    Colour::from_rgba(if next { GREEN_RGBA } else { YELLOW_RGBA }),
                    &format!(
                        "All dynamic objects are now {} for you.",
                        if next { "SHOWN" } else { "HIDDEN" }
                    ),
                );
                true
            }
            _ => false,
        }
    }
}

#[main]
pub fn game_main() {
    SetGameModeText("streamer-rs Example");
    Class::add(
        0,
        0,
        Vector3::new(1481.0, -1740.0, 14.0),
        0.0,
        Default::default(),
    );

    let gm = register!(BasicGameMode::new());
    let streamer = Streamer::init(&gm);

    {
        let mut gm_mut = gm.borrow_mut();
        gm_mut.streamer = Some(streamer);
        gm_mut.seed_world_objects();
    }
}
