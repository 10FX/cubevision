//! Only decode thumbnails for the current page. Full-resolution JPEGs stay
//! available for the main preview even when excluded from the dataset.
use super::*;
use egui::{Color32, Stroke, StrokeKind, vec2};

#[derive(Default)]
pub(super) struct Strip {
    history: picks::History,
    thumbs: std::collections::HashMap<usize, Option<egui::TextureHandle>>,
    pub(super) exact: Option<usize>,
}
#[derive(Default)]
pub(super) struct Review {
    pub(super) changed: bool,
    pub(super) seek: Option<usize>,
}
impl Strip {
    pub(super) fn show(&mut self, ui: &mut Ui, dir: &Path, take: &mut Take, ix: usize) -> Review {
        let mut result = Review::default();
        let mode = take.plan.mode;
        let (label, group) = take.frame_group(ix);
        let count = take.frames.len();
        let cols = ((ui.available_width() + 6.) / 94.).floor().clamp(3., 16.) as usize;
        let start = group.start + ((ix - group.start) / cols) * cols;
        let end = (start + cols).min(group.end);
        let selected = |f: &&Sample| f.selectable(mode) && f.included(mode);
        let total = take.frames.iter().filter(|f| f.selectable(mode)).count();
        let kept = take.frames.iter().filter(selected).count();
        let local = take.frames[group.clone()].iter().filter(selected).count();
        let eligible = take.frames[group.clone()].iter().filter(|f| f.selectable(mode)).count();
        let state = if matches!(mode, Mode::Static | Mode::Calibration) {
            Some(canonical(&Cube::solved().apply(&take.plan.scramble)))
        } else {
            None
        };
        let mut action = None;
        let mut undo = false;
        let mut range = ix..ix + 1;
        let has_input = !ui.ctx().wants_keyboard_input() && !ui.input(|i| i.modifiers.any());
        let key = |key| has_input && ui.input(|i| i.key_pressed(key));
        let yes = key(egui::Key::K);
        let no = key(egui::Key::X);
        if key(egui::Key::ArrowLeft) {
            result.seek = Some(ix.saturating_sub(1));
        }
        if key(egui::Key::ArrowRight) {
            result.seek = Some((ix + 1).min(count - 1));
        }
        ui.separator();
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().button_padding = vec2(9., 4.);
            ui.label(t::strong("Frames", 18.));
            ui.colored_label(t::GOOD, format!("{kept} / {total} kept"));
            if ui.add_enabled(group.start > 0, egui::Button::new("‹ Group")).clicked() {
                result.seek = Some(take.frame_group(group.start - 1).1.start);
            }
            ui.label(t::strong(format!("{label}    {local}/{eligible}"), 15.));
            if ui.add_enabled(group.end < count, egui::Button::new("Group ›")).clicked() {
                result.seek = Some(group.end);
            }
            if ui.button("Keep group").on_hover_text("Keep all usable frames in this group, including previously skipped frames").clicked()
            {
                range = group.clone();
                action = Some(Pick::Keep);
            }
            if ui.button("Skip group").clicked() {
                range = group.clone();
                action = Some(Pick::Skip);
            }
            if ui.add_enabled(self.history.can_undo(), egui::Button::new("Undo")).clicked() {
                undo = true;
            }
            if mode.quiet() {
                if let Some(state) = state.as_ref() {
                    let tip = "Whole take • up to one match per 250 ms. Preserve previous choices.";
                    if ui.button("Best 4/s").on_hover_text(tip).clicked() {
                        let matches = take.best_stills(state);
                        result.changed = self.history.apply(take, matches, Pick::Keep);
                    }
                    let tip = "Whole take • keep undecided crops with at least 80% agreement and no turn detected.";
                    if ui.button("Keep matches").on_hover_text(tip).clicked() {
                        let matches = take
                            .frames
                            .iter()
                            .enumerate()
                            .filter(|(_, f)| f.pick == Pick::Default && f.matches_state(state))
                            .map(|(i, _)| i)
                            .collect::<Vec<_>>();
                        result.changed = self.history.apply(take, matches, Pick::Keep);
                    }
                }
                let tip = "Whole take • keep undecided frames. Skipped frames stay out.";
                if ui.button("Keep remaining").on_hover_text(tip).clicked() {
                    let remaining =
                        take.frames.iter().enumerate().filter(|(_, f)| f.pick == Pick::Default).map(|(i, _)| i).collect::<Vec<_>>();
                    result.changed = self.history.apply(take, remaining, Pick::Keep);
                }
            }
        });
        self.thumbs.retain(|i, _| (start..end).contains(i));
        let size = ((ui.available_width() + 6.) / cols as f32 - 6.).floor().min(102.);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.;
            for i in start..end {
                let f = &take.frames[i];
                let tex = self.thumbs.entry(i).or_insert_with(|| {
                    let img = image::open(dir.join(f.image.as_ref()?)).ok()?.thumbnail(100, 100);
                    let rgb = if take.mirrored { img.fliph() } else { img }.into_rgb8();
                    Some(ui.ctx().load_texture(
                        format!("crop-{i}"),
                        egui::ColorImage::from_rgb([rgb.width() as usize, rgb.height() as usize], rgb.as_raw()),
                        egui::TextureOptions::LINEAR,
                    ))
                });
                let usable = f.selectable(mode);
                let included = f.included(mode);
                let (text, color) = if !usable {
                    ("No crop", t::FAINT)
                } else if included {
                    ("Kept", t::GOOD)
                } else if f.pick == Pick::Skip {
                    ("Skipped", t::ERROR)
                } else {
                    ("Keep", t::MUTED)
                };
                ui.vertical(|ui| {
                    ui.set_width(size);
                    ui.spacing_mut().item_spacing.y = 2.;
                    let (rect, response) = ui.allocate_exact_size(vec2(size, size), egui::Sense::click());
                    let painter = ui.painter();
                    painter.rect_filled(rect, 5., t::PANEL);
                    if let Some(texture) = tex {
                        let tint = if f.pick == Pick::Skip { Color32::from_gray(95) } else { Color32::WHITE };
                        painter.image(texture.id(), rect.shrink(2.), egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1., 1.)), tint);
                    } else {
                        painter.text(rect.center(), egui::Align2::CENTER_CENTER, "No image", egui::FontId::proportional(12.), t::MUTED);
                    }
                    let border = if ix == i {
                        t::LABEL
                    } else if response.hovered() {
                        t::WHITE
                    } else {
                        t::LINE
                    };
                    painter.rect_stroke(rect, 5., Stroke::new(if ix == i { 2.5 } else { 1. }, border), StrokeKind::Inside);
                    let badge = egui::Rect::from_min_size(rect.left_top() + vec2(3., 3.), vec2(41., 17.));
                    painter.rect_filled(badge, 3., Color32::from_black_alpha(190));
                    painter.text(
                        badge.center(),
                        egui::Align2::CENTER_CENTER,
                        format!("#{}", i + 1),
                        egui::FontId::proportional(12.),
                        t::WHITE,
                    );
                    if let Some(s) = state.as_ref()
                        && let Some(fit) = f.fit(s)
                    {
                        let p = egui::Rect::from_min_size(rect.right_bottom() - vec2(44., 20.), vec2(41., 17.));
                        painter.rect_filled(p, 3., Color32::from_black_alpha(205));
                        painter.text(
                            p.center(),
                            egui::Align2::CENTER_CENTER,
                            format!("{:.0}%", fit * 100.),
                            egui::FontId::proportional(12.),
                            if f.matches_state(s) { t::GOOD } else { t::WARNING },
                        );
                    }
                    if response.clicked() {
                        result.seek = Some(i);
                    }
                    if response.secondary_clicked() && usable {
                        range = i..i + 1;
                        action = Some(Pick::Skip);
                        result.seek = Some(i);
                    }
                    response.on_hover_text(format!("{} ms • Click to inspect, right-click to skip", f.ms));
                    ui.spacing_mut().button_padding = vec2(5., 1.);
                    ui.spacing_mut().interact_size.y = 22.;
                    if ui
                        .add_enabled(usable, egui::Button::new(RichText::new(text).size(13.).color(color)).min_size(vec2(size, 22.)))
                        .clicked()
                    {
                        result.seek = Some(i);
                        range = i..i + 1;
                        action = Some(if included { Pick::Skip } else { Pick::Keep });
                    }
                });
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().button_padding = vec2(9., 4.);
            if ui.add_enabled(start > 0, egui::Button::new("‹ Page")).clicked() {
                result.seek = Some(start - 1);
            }
            ui.label(t::muted(format!("{}–{} / {count}", start + 1, end)));
            if ui.add_enabled(end < count, egui::Button::new("Page ›")).clicked() {
                result.seek = Some(end);
            }
            let usable = take.frames[ix].selectable(mode);
            if ui.add_enabled(usable, egui::Button::new("Keep  [K]")).clicked() || yes {
                action = Some(Pick::Keep);
            }
            if ui.add_enabled(usable, egui::Button::new("Skip  [X]")).clicked() || no {
                action = Some(Pick::Skip);
            }
            ui.label(t::muted(if mode.quiet() {
                "Only kept frames export. K / X also advance."
            } else {
                "Skipping a frame preserves the turn. K / X also advance."
            }));
        });
        if let Some(pick) = action {
            result.changed |= self.history.apply(take, range, pick);
            if yes || no {
                result.seek = Some((ix + 1).min(count - 1));
            }
        }
        if undo {
            result.changed |= self.history.undo(take);
        }
        result
    }
}
