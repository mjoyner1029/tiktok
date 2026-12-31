"use strict";
const $ = id => document.getElementById(id);
const references = [];
const footage = [];
let reportUrl = null;
function addFiles(target, added, limit) {
  for (const file of added) {
    if (target.length >= limit) break;
    if (file.size && !target.some(f => f.name === file.name && f.size === file.size &&
        f.lastModified === file.lastModified)) target.push(file);
  }
}
function connectDrop(id, input, add) {
  const zone = $(id);
  $(input).addEventListener("change", event => {
    add([...event.target.files]);
    event.target.value = "";
  });
  zone.addEventListener("dragover", event => {
    event.preventDefault();
    zone.classList.add("active");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("active"));
  zone.addEventListener("drop", event => {
    event.preventDefault();
    zone.classList.remove("active");
    add([...event.dataTransfer.files]);
  });
}
document.addEventListener("dragover", event => event.preventDefault());
document.addEventListener("drop", event => event.preventDefault());

function showFiles(listId, files) {
  $(listId).replaceChildren(...files.map((file, i) => {
    const item = document.createElement("li");
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "Remove";
    remove.setAttribute("aria-label", "Remove " + file.name);
    remove.onclick = () => { files.splice(i, 1); showFiles(listId, files); };
    item.append(document.createTextNode(file.name + " "), remove);
    return item;
  }));
}
connectDrop("reference-drop", "reference", files => {
  addFiles(references, files, 4);
  showFiles("reference-list", references);
});
$("link").addEventListener("drop", event => {
  const links = (event.dataTransfer.getData("text/uri-list") ||
    event.dataTransfer.getData("text/plain")).split(/\r?\n/).map(s => s.trim())
    .filter(s => s && !s.startsWith("#"));
  if (!links.length) return;
  event.preventDefault();
  $("link").value = [$("link").value.trim(), ...links].filter(Boolean).join("\n");
});
$("swap-reference").addEventListener("click", () => {
  references.length = 0;
  $("link").value = "";
  $("reference").value = "";
  showFiles("reference-list", references);
  $("overlay-font").value = "";
  $("link").focus();
});
connectDrop("footage-drop", "footage", files => {
  addFiles(footage, files, 160);
  showFiles("footage-list", footage);
});

$("title-style").addEventListener("change", () => {
  $("editorial-subtitle-wrap").hidden = $("title-style").value !== "editorial";
});

$("camera-lut").addEventListener("change", () => {
  $("lut-settings").hidden = !$("camera-lut").files.length;
});
function showStyle(style) {
  const names = {
    hard_cut: "Hard cut",
    dissolve: "Dissolve",
    directional_wipe: "Directional wipe",
    radial_iris: "Radial iris",
    white_flash: "White flash",
    dip_to_black: "Dip to black",
    whip_blur: "Directional whip",
    cross_zoom: "Cross-zoom",
    unclassified: "Unclassified transition"
  };
  const effectCount = style.transitions.filter(t => t.rendered === "approximated").length;
  const cameraCount = style.shots.filter(s => s.camera_keyframes.length > 0).length;
  const timingCount = style.shots.filter(s => s.timing_keyframes.length > 0).length;
  $("style-summary").textContent =
    `${style.shots.length} shots · ${cameraCount} keyframed camera moves · ${timingCount} retimed shots · ${effectCount} transition effects and ${style.flash_times.length} in-shot flashes rendered from ${style.cadence.reference_flash_pulses} detected in the references. ${style.viewfinder.status}.` +
    (style.viewfinder.font ? ` Font: ${style.viewfinder.font} (${style.viewfinder.font_match}).` : "") +
    (style.editorial_title?.rendered ? ` Editorial title rendered for ${style.editorial_title.duration.toFixed(2)}s (selected preset, not a detected font).` : "");
  if (style.color_pipeline.hdr_inputs_converted) {
    $("style-summary").textContent += ` HDR converted to SDR in ${style.color_pipeline.hdr_inputs_converted} input(s).`;
  }
  if (style.color_pipeline.camera_lut) {
    const lut = style.color_pipeline.camera_lut;
    $("style-summary").textContent += ` Camera LUT normalized ${lut.footage_inputs} original clip(s) to Rec.709 before matching; reference unchanged.`;
  }
  if (style.audio_rhythm.adjusted_cuts) {
    $("style-summary").textContent += ` ${style.audio_rhythm.adjusted_cuts} cuts nudged to reference soundtrack accents.`;
  } else if (style.audio_rhythm.status === "no_clear_sync") {
    $("style-summary").textContent += " No clear audio-cut pattern; visual timing preserved.";
  }
  if (style.encoded_review) {
    const review = style.encoded_review;
    const cadence = review.cadence_evidence;
    $("style-summary").textContent += ` Encoded review: ${review.verified_frames} frames verified; ${review.corrections_accepted}/${review.corrections_attempted} color refinements accepted.`;
    if (cadence.observed_near_plan !== undefined) {
      $("style-summary").textContent += ` ${cadence.observed_near_plan}/${cadence.planned_hard_boundaries} planned hard cuts independently detected (visual evidence only).`;
    }
    $("style-summary").textContent += " This is not a cinematic similarity score.";
  }
  const plan = style.planning;
  $("planning-summary").textContent = plan.status === "off"
    ? `${style.direction.changed_from_cadence_plan} shot choices changed after matching reference framing and movement. Local AI was off.`
    : `Local AI changed ${plan.changed_shots} of ${style.shots.length} shot choices (${plan.model}). ${plan.note}`;
  $("shots").replaceChildren(...style.shots.map((shot, i) => {
    const item = document.createElement("li");
    const transition = style.transitions[i - 1];
    const entry = transition ? `${names[transition.type] || transition.type}${transition.direction ? " " + transition.direction : ""} (${transition.rendered}${transition.moving_inputs ? ", both clips moving" : ""}), ` : "";
    item.textContent =
      `${shot.time.toFixed(2)}s: ${entry}reference ${shot.style_reference} at ${shot.reference_time.toFixed(2)}s, clip ${shot.source} at ${shot.source_time.toFixed(2)}s, ` +
      `${shot.direction.reference_framing} (reference) → ${shot.direction.source_framing} (selected), ${shot.grade}${shot.grade_curve === "hyperframes_cubic" ? " (smooth cubic curve)" : ""}, motion: ${shot.motion}${shot.timing_keyframes.length ? ", keyframed speed" : ""}` +
      (shot.encoded_review ? `. Encoded review: ${shot.encoded_review.reason}` : "") +
      (shot.direction.possible_cut_inside_source ? ". Source may already contain a cut" : "") +
      (shot.selection === "local_vision" ? `. AI pick${shot.selection_reason ? ": " + shot.selection_reason : ""}` : "");
    return item;
  }));
  $("unmatched").replaceChildren(...style.not_reconstructed.map(label => {
    const item = document.createElement("li");
    item.textContent = label;
    return item;
  }));
}

$("ai-planning").addEventListener("change", () => {
  $("story-note-wrap").hidden = !$("ai-planning").checked;
});
function updateDurationInput() {
  const custom = $("duration-mode").value === "custom";
  $("duration-entry").hidden = !custom;
  $("duration-seconds").disabled = !custom;
  const whole = $("duration-mode").value === "full_trip";
  if (whole) {
    $("frame-shape").value = "footage";
    $("framing").value = "fit";
  }
  $("frame-shape").disabled = whole;
  $("framing").disabled = whole;
}
$("duration-mode").addEventListener("change", updateDurationInput);
updateDurationInput();

$("editor").addEventListener("submit", async event => {
  event.preventDefault();
  if ($("render").disabled) return;
  const urls = [...new Set($("link").value.split(/\s+/).filter(Boolean))];
  if ((!urls.length && !references.length) || !footage.length) {
    $("status").textContent = "Add a reference and at least one footage clip.";
    return;
  }
  if (urls.length + references.length > 4) {
    $("status").textContent = "Use up to four reference links or files total.";
    return;
  }
  if (urls.length && $("soundtrack").value === "reference") {
    $("status").textContent = "Reference audio needs an uploaded file. Choose original audio or mute for URLs.";
    return;
  }
  const files = [...references, ...footage];
  const font = $("design-match").checked ? $("overlay-font").files[0] : null;
  if (font) {
    if (font.size > 8 * 1024 ** 2) {
      $("status").textContent = "Use a TTF or OTF font under 8 MiB.";
      return;
    }
    files.push(font);
  }
  const lut = $("camera-lut").files[0];
  if (lut) {
    if (!lut.name.toLowerCase().endsWith(".cube") || lut.size > 16 * 1024 ** 2) {
      $("status").textContent = "Use a 3D .cube LUT under 16 MiB.";
      return;
    }
    files.push(lut);
  }
  const lengths = files.map(file => file.size);
  if (lengths.reduce((n, size) => n + size, 0) > 4 * 1024 ** 3) {
    $("status").textContent = "The combined upload must be no larger than 4 GB.";
    return;
  }
  const manifest = new TextEncoder().encode(JSON.stringify({
    lengths,
    reference_urls: urls,
    reference_file_count: references.length,
    recording_overlay: true,
    soundtrack: $("soundtrack").value,
    framing: $("framing").value,
    frame_shape: $("frame-shape").value,
    has_overlay_font: Boolean(font),
    has_camera_lut: Boolean(lut),
    camera_lut_matrix: $("lut-matrix").value,
    camera_lut_range: $("lut-range").value,
    sensitivity: Number($("sensitivity").value),
    color_match: $("color-match").checked,
    auto_review: $("auto-review").checked,
    design_match: $("design-match").checked,
    viewfinder_label: $("overlay-label").value.trim(),
    overlay_mode: $("title-style").value,
    editorial_subtitle: $("title-style").value === "editorial" ? $("editorial-subtitle").value.trim() : "",
    duration_mode: $("duration-mode").value,
    duration_seconds: $("duration-mode").value === "custom" ? $("duration-seconds").valueAsNumber : null,
    ai_planning: $("ai-planning").checked,
    story_note: $("ai-planning").checked ? $("story-note").value.trim() : ""
  }));
  const header = new DataView(new ArrayBuffer(4));
  header.setUint32(0, manifest.byteLength);
  $("render").disabled = true;
  $("result").hidden = true;
  $("status").textContent = $("ai-planning").checked
    ? "Choosing footage with local AI, then rendering. Keep this tab open."
    : "Analyzing transitions, motion and color, then rendering. Keep this tab open.";
  try {
    const response = await fetch("/edit", {
      method: "POST",
      headers: {
        "X-Editor-Token": document.querySelector('meta[name="editor-token"]').content,
        "Content-Type": "application/octet-stream"
      },
      body: new Blob([header.buffer, manifest, ...files])
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "The edit could not be created.");
    const {duration, reference_duration, reference_count, cuts, width, height, footage_used} = data.profile;
    $("profile").textContent =
      `${duration.toFixed(1)}s edit / ${reference_duration.toFixed(1)}s across ${reference_count} reference${reference_count === 1 ? "" : "s"} · ${cuts} timeline cuts · ${width} × ${height} · ${footage_used} footage clips used`;
    const coverage = data.profile.source_coverage;
    if (coverage) {
      $("profile").textContent += ` · ${coverage.usable_sources}/${coverage.uploaded} sources used; ${coverage.skipped.length} unusable (see report)`;
    }
    showStyle(data.profile.style);
    const letterboxed = data.profile.references.filter(ref => ref.analyzed_active_picture).length;
    if (letterboxed) $("style-summary").textContent += ` Ignored black borders in ${letterboxed} reference(s).`;
    $("video").src = data.video;
    $("download").href = data.video;
    if (reportUrl) URL.revokeObjectURL(reportUrl);
    reportUrl = URL.createObjectURL(new Blob([JSON.stringify(data.profile, null, 2)], {type: "application/json"}));
    $("download-report").href = reportUrl;
    const version = data.video.split("/").pop().replace(/\.mp4$/, "");
    $("download").download = "reference-cut-" + version + ".mp4";
    $("download-report").download = "reference-cut-" + version + "-report.json";
    $("result").hidden = false;
    $("status").textContent = "Your edit is ready.";
  } catch (error) {
    $("status").textContent = error instanceof TypeError
      ? "Could not reach the local editor. Check whether it is still running."
      : error.message;
  } finally {
    $("render").disabled = false;
  }
});
