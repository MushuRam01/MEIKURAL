const token = document.querySelector('meta[name="meikural-token"]').content;
let active = null;
const uploadNames = new Map();
const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function api(url, body) {
  const response = await fetch(
    url,
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Meikural-Token": token,
          },
          body: JSON.stringify(body),
        },
  );
  const value = await response.json();
  if (!response.ok) throw Error(value.error || response.statusText);
  return value;
}
function text(id, value) {
  $(id).textContent = value;
}
function node(tag, value) {
  let n = document.createElement(tag);
  n.textContent = value;
  return n;
}
function time(s) {
  return Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0");
}
function setBusy(value) {
  document.body.setAttribute("aria-busy", String(value));
  text("connection", value ? "Processing…" : "Ready on this computer");
  for (const id of ["analyse", "consolidate", "rollback"])
    $(id).disabled = value;
}
function activateTab(name, focus = false) {
  if (!["analyse", "saved", "learning"].includes(name)) name = "analyse";
  for (const button of document.querySelectorAll("[data-tab]")) {
    const selected = button.dataset.tab === name;
    button.setAttribute("aria-selected", String(selected));
    button.tabIndex = selected ? 0 : -1;
    $(button.getAttribute("aria-controls")).hidden = !selected;
    if (selected && focus) button.focus();
  }
  window.history.replaceState(null, "", "#" + name);
}
function feedbackFields() {
  for (const group of document.querySelectorAll("[data-feedback-kind]"))
    group.hidden = group.dataset.feedbackKind !== $("kind").value;
}
async function job(value) {
  text("error", "");
  setBusy(true);
  try {
    for (;;) {
      let j = await api("/api/jobs/" + value.job_id);
      text("progress", j.progress || j.state);
      if (j.state === "failed") throw Error(j.error);
      if (j.state === "complete") return j.result;
      await sleep(1000);
    }
  } finally {
    setBusy(false);
  }
}

function fail(error) {
  text("error", error.message);
  text("progress", "Stopped; no failed operation was silently accepted.");
}
async function refresh() {
  let s = await api("/api/state");
  text("version", s.version);
  text("class-count", String(Object.keys(s.labels).length));
  text("recent-count", String(s.analyses.length));
  text(
    "learning-status",
    s.feedback.learning_enabled ? "Review enabled" : "Off",
  );
  text("connection", s.busy ? "Processing…" : "Ready on this computer");
  $("stage").disabled = !active || !s.feedback.learning_enabled;
  $("learning").checked = s.feedback.learning_enabled;
  $("label").replaceChildren(node("option", "Choose an existing concept"));
  $("label").firstChild.value = "";
  Object.entries(s.labels)
    .sort((a, b) => a[1].localeCompare(b[1]))
    .forEach(([id, name]) => {
      let o = node("option", name);
      o.value = id;
      $("label").append(o);
    });
  $("staged").replaceChildren();
  for (let f of s.feedback.feedback.filter((f) => f.status !== "withdrawn")) {
    let l = node("label", "");
    l.className = "inline";
    let c = document.createElement("input");
    c.type = "checkbox";
    c.value = f.id;
    c.className = "feedback-id";
    l.append(
      c,
      node(
        "span",
        f.kind +
          " (" +
          f.status +
          ") · " +
          (f.payload.new_label ||
            s.labels[f.payload.label_id] ||
            f.payload.notes ||
            "review") +
          " · " +
          f.payload.reviewer,
      ),
    );
    $("staged").append(l);
  }
  $("releases").replaceChildren();
  for (let r of s.feedback.releases.filter((r) => r.status === "published")) {
    let o = node(
      "option",
      r.id + (r.id === s.feedback.active_release ? " (active)" : ""),
    );
    o.value = r.id;
    $("releases").append(o);
  }
  $("history").replaceChildren(node("h3", "Saved analyses"));
  for (let r of s.analyses) {
    let b = node("button", r.audio + " · " + r.decision);
    b.className = "secondary";
    b.style.margin = "4px";
    b.onclick = () =>
      api("/api/analysis/" + r.id)
        .then(show)
        .catch(fail);
    $("history").append(b);
  }
  let review = await api("/api/acquisition");
  $("acquisition").replaceChildren(node("h3", "Review suggestions"));
  for (let r of review) {
    let b = node(
      "button",
      r.path.split("/").pop() + " · priority " + r.priority.toFixed(2),
    );
    b.className = "secondary";
    b.style.margin = "4px";
    b.onclick = () =>
      api("/api/analysis/" + r.analysis_id)
        .then(show)
        .catch(fail);
    $("acquisition").append(b);
  }
  if (!review.length)
    $("acquisition").append(
      node("p", "No eligible unregistered learning observations yet."),
    );
  text(
    "diagnostics",
    JSON.stringify(
      {
        selection: s.selection,
        calibration: s.calibration,
        annotations: s.annotation_import,
        phrase_pilot: s.phrase_pilot,
      },
      null,
      2,
    ),
  );
}
function show(r) {
  active = r;
  activateTab("analyse");
  text(
    "review-context",
    "Reviewing: " +
      (uploadNames.get(r.audio_path) || r.audio_path.split("/").pop()),
  );
  $("stage").disabled = !$("learning").checked;
  $("result").hidden = false;
  text(
    "result-title",
    uploadNames.get(r.audio_path) || r.audio_path.split("/").pop(),
  );
  text("explanation", r.explanation.text);
  text("decision", r.decision.state);
  text(
    "coverage",
    r.usable_windows +
      " usable windows · " +
      r.failed_windows +
      " failures · " +
      r.unresolved_duration_s.toFixed(1) +
      "s unresolved",
  );
  $("input-audio").src = "/api/audio/" + r.id;
  $("plot").src = "/api/plot/" + r.id;
  $("plot-download").href = $("plot").src;
  $("download").href = "/api/export/" + r.id;
  $("end").value = r.duration_s.toFixed(3);
  $("ranking").replaceChildren();
  for (let c of r.ranking.slice(0, 7)) {
    let tr = document.createElement("tr");
    tr.append(node("td", c.name), node("td", c.score.toFixed(4)));
    $("ranking").append(tr);
  }
  text(
    "music",
    r.melody
      ? "Experimental Sa: " +
          (r.melody.tuning.selected_hz?.toFixed(2) || "not found") +
          " Hz. Estimated voiced fraction: " +
          (r.melody.measurements.estimated_voiced_fraction * 100).toFixed(1) +
          "%. Agreement is not calibrated confidence. No named pakad or ornament claim."
      : "Melody analysis not requested. Encoder features have no assigned swara meanings.",
  );
  if (r.melody) {
    let image = document.createElement("img");
    image.alt =
      "Experimental absolute pitch and tonic-relative contour, with gaps preserved";
    image.src = "/api/melody-plot/" + r.id;
    $("music").append(image);
    let m = r.melody.measurements;
    $("music").append(
      node(
        "p",
        "Pitch median: " +
          (m.pitch_median_hz?.toFixed(1) || "unavailable") +
          " Hz. Register and motion measurements are stored in the JSON; they do not uniquely identify a raag.",
      ),
    );
  }
  $("timeline").replaceChildren();
  for (let row of r.timeline) {
    let tr = document.createElement("tr");
    tr.append(
      node("td", time(row.start_s) + "–" + time(row.end_s)),
      node("td", row.state),
      node("td", row.ranking?.[0]?.name || "unavailable"),
    );
    $("timeline").append(tr);
  }
  $("references").replaceChildren();
  let refs = [],
    seen = new Set();
  for (let w of r.windows)
    for (let ref of w.references || []) {
      let key = ref.file_checksum + ":" + ref.start_s;
      if (!seen.has(key)) {
        seen.add(key);
        refs.push(ref);
      }
    }
  refs.slice(0, 8).forEach((ref, i) => {
    let div = document.createElement("div");
    div.append(
      node(
        "p",
        (ref.label_name || ref.label_raw) +
          " · " +
          time(ref.start_s) +
          "–" +
          time(ref.end_s) +
          " · cosine " +
          ref.cosine.toFixed(3),
      ),
    );
    let audio = document.createElement("audio");
    audio.controls = true;
    audio.preload = "none";
    audio.src = "/api/reference/" + r.id + "/" + i;
    div.append(audio);
    $("references").append(div);
  });
  $("phrases").replaceChildren();
  for (let p of r.phrase_matches || [])
    $("phrases").append(
      node(
        "p",
        time(p.input_start_s) +
          "–" +
          time(p.input_end_s) +
          " resembles source-annotated " +
          p.reference.concept_name +
          " phrase " +
          p.reference.label +
          "; mean contour error " +
          p.register_aware_mean_cents_error.toFixed(1) +
          " cents. Experimental, not proof of raag identity.",
      ),
    );
  if (!r.phrase_matches.length)
    $("phrases").append(
      node(
        "p",
        "No phrase comparisons available. This does not establish absence of a musical feature.",
      ),
    );
}
$("analyse").onclick = async () => {
  try {
    if (!$("path").value.trim())
      throw Error("Choose an audio file or enter its local path first.");
    $("analyse").disabled = true;
    let r = await job(
      await api("/api/analyse", {
        path: $("path").value,
        melody: $("melody").checked,
      }),
    );
    show(r);
    await refresh();
    text("progress", "Analysis complete.");
  } catch (e) {
    fail(e);
  } finally {
    $("analyse").disabled = false;
  }
};
$("upload").onchange = async () => {
  try {
    if (!$("upload").files.length) return;
    let data = new FormData();
    data.append("audio", $("upload").files[0]);
    let response = await fetch("/api/upload", {
      method: "POST",
      headers: { "X-Meikural-Token": token },
      body: data,
    });
    let r = await response.json();
    if (!response.ok) throw Error(r.error);
    $("path").value = r.path;
    uploadNames.set(r.path, r.original_name);
    text("selected-file", r.original_name);
    text("progress", "Selected " + r.original_name);
  } catch (e) {
    fail(e);
  }
};
$("learning").onchange = async () => {
  try {
    await api("/api/learning", { enabled: $("learning").checked });
    await refresh();
  } catch (e) {
    fail(e);
  }
};
$("stage").onclick = async () => {
  try {
    if (!active) throw Error("Analyse audio first");
    await api("/api/feedback", {
      analysis_id: active.id,
      kind: $("kind").value,
      reviewer: $("reviewer").value,
      label_id: $("label").value,
      new_label: $("new-label").value,
      start_s: Number($("start").value),
      end_s: Number($("end").value),
      frequency_hz: Number($("sa").value),
      notes: $("notes").value,
    });
    await refresh();
    text("progress", "Feedback staged; active model unchanged.");
  } catch (e) {
    fail(e);
  }
};
$("consolidate").onclick = async () => {
  try {
    let r = await job(
      await api("/api/consolidate", {
        ids: [...document.querySelectorAll(".feedback-id:checked")].map(
          (n) => n.value,
        ),
        reviewer: $("reviewer").value,
        authorised: $("authorise").checked,
      }),
    );
    text("progress", "Candidate " + r.id + ": " + r.status);
    $("authorise").checked = false;
    await refresh();
  } catch (e) {
    fail(e);
  }
};
$("withdraw").onclick = async () => {
  try {
    await api("/api/withdraw", {
      ids: [...document.querySelectorAll(".feedback-id:checked")].map(
        (n) => n.value,
      ),
      reviewer: $("reviewer").value,
      authorised: $("authorise").checked,
    });
    $("authorise").checked = false;
    await refresh();
    text(
      "progress",
      "Selected feedback withdrawn; releases containing it cannot be reactivated.",
    );
  } catch (e) {
    fail(e);
  }
};
$("rollback").onclick = async () => {
  try {
    await api("/api/rollback", {
      release_id: $("releases").value,
      reviewer: $("reviewer").value,
      authorised: $("rollback-auth").checked,
    });
    $("rollback-auth").checked = false;
    await refresh();
    text("progress", "Selected published version activated.");
  } catch (e) {
    fail(e);
  }
};
$("review-annotations").onclick = () =>
  api("/api/annotation-review")
    .then((r) => text("annotation-review", JSON.stringify(r, null, 2)))
    .catch(fail);
for (const button of document.querySelectorAll("[data-tab]")) {
  button.onclick = () => activateTab(button.dataset.tab);
  button.onkeydown = (event) => {
    const tabs = [...document.querySelectorAll("[data-tab]")];
    let index = tabs.indexOf(button);
    if (event.key === "ArrowRight") index = (index + 1) % tabs.length;
    else if (event.key === "ArrowLeft")
      index = (index + tabs.length - 1) % tabs.length;
    else if (event.key === "Home") index = 0;
    else if (event.key === "End") index = tabs.length - 1;
    else return;
    event.preventDefault();
    activateTab(tabs[index].dataset.tab, true);
  };
}
$("kind").onchange = feedbackFields;
$("path").oninput = () =>
  text(
    "selected-file",
    $("path").value.trim()
      ? "Local file: " + $("path").value.split("/").pop()
      : "No audio selected yet.",
  );
feedbackFields();
activateTab(window.location.hash.slice(1));
refresh().catch(fail);
