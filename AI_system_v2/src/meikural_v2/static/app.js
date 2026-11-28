const $ = (id) => document.getElementById(id),
  token = document.querySelector('meta[name="meikural-token"]').content;
let active = null;
const names = new Map();
const write = (id, value) => {
  $(id).textContent = value;
};
function element(tag, text) {
  const n = document.createElement(tag);
  n.textContent = text;
  return n;
}
function fail(error) {
  write("error", error.message);
  write("learning-progress", error.message);
}
async function api(url, body) {
  const r = await fetch(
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
  const data = await r.json();
  if (!r.ok) throw Error(data.error || r.statusText);
  return data;
}
function busy(value) {
  document.body.classList.toggle("busy", value);
  document.body.setAttribute("aria-busy", String(value));
  for (const id of ["analyse", "consolidate", "rollback"])
    $(id).disabled = value;
  write(
    "status",
    value ? "Processing on this workstation" : "Ready on this workstation",
  );
}
async function job(submission) {
  busy(true);
  write("error", "");
  try {
    for (;;) {
      const r = await api("/api/jobs/" + submission.job_id);
      write("progress", r.progress || r.state);
      write("learning-progress", r.progress || r.state);
      if (["failed", "refused"].includes(r.state)) throw Error(r.error);
      if (r.state === "complete") return r.result;
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }
  } finally {
    busy(false);
  }
}
function scoreRow(label, score) {
  const row = element("div", "");
  row.className = "score-row";
  const text = element("div", "");
  text.className = "score-text";
  text.append(element("span", label), element("span", score.toFixed(3)));
  const track = element("div", "");
  track.className = "track";
  const fill = element("div", "");
  fill.className = "fill";
  fill.style.width = Math.max(0, Math.min(1, score)) * 100 + "%";
  track.append(fill);
  row.append(text, track);
  return row;
}
async function refresh() {
  const s = await api("/api/state");
  write("version", s.version + " / " + s.learning.active);
  write("kind", s.kind.replaceAll("_", " "));
  write("classes", Object.keys(s.labels).length + " candidate raags");
  busy(s.busy);
  $("enabled").checked = s.learning.enabled;
  $("stage").disabled = !active || !s.learning.enabled;
  $("label").replaceChildren(element("option", "Choose a concept"));
  $("label").firstChild.value = "";
  for (const [id, name] of Object.entries(s.labels).sort((a, b) =>
    a[1].localeCompare(b[1]),
  )) {
    const o = element("option", name);
    o.value = id;
    $("label").append(o);
  }
  $("analyses").replaceChildren();
  for (const r of s.analyses) {
    const button = element("button", r.audio + " · " + r.top);
    button.onclick = () =>
      api("/api/analysis/" + r.id)
        .then(show)
        .catch(fail);
    $("analyses").append(button);
  }
  if (!s.analyses.length)
    $("analyses").append(
      element("p", "Your saved performances will appear here."),
    );
  $("feedback").replaceChildren();
  for (const f of s.learning.feedback.filter((f) => f.status === "staged")) {
    const label = element("label", "");
    label.className = "inline";
    const c = document.createElement("input");
    c.type = "checkbox";
    c.className = "feedback-id";
    c.value = f.id;
    label.append(
      c,
      element(
        "span",
        (s.labels[f.payload.label_id] ||
          f.payload.new_label ||
          f.payload.label_id) +
          " · " +
          f.payload.reviewer,
      ),
    );
    $("feedback").append(label);
  }
  $("releases").replaceChildren();
  for (const r of s.learning.releases) {
    const o = element(
      "option",
      r.id + (r.id === s.learning.active ? " (active)" : ""),
    );
    o.value = r.id;
    $("releases").append(o);
  }
  $("queue").replaceChildren();
  const eligible = s.suggestions;
  for (const r of eligible.slice(0, 5)) {
    const b = element("button", r.audio + " — " + r.reason);
    b.className = "secondary";
    b.onclick = () =>
      api("/api/analysis/" + r.id)
        .then(show)
        .catch(fail);
    $("queue").append(b);
  }
  if (!eligible.length)
    $("queue").append(
      element(
        "p",
        "No eligible observations yet. Protected evaluation audio is excluded.",
      ),
    );
  $("metrics").replaceChildren();
  for (const [label, value] of [
    ["Internal selection", s.development.selection.accuracy],
    ["Internal calibration", s.development.calibration.accuracy],
    ["External top-1 (base)", s.evaluation?.top1],
    ["External top-3 (base)", s.evaluation?.top3],
  ]) {
    const box = element("div", "");
    box.className = "stat";
    box.append(
      element(
        "strong",
        value === undefined ? "Pending" : (value * 100).toFixed(1) + "%",
      ),
      element("span", label),
    );
    $("metrics").append(box);
  }
  if (s.evaluation) {
    $("confusion").src = "/api/confusion/songs";
    $("confusion-chunks").src = "/api/confusion/chunks";
  }
}
function show(r) {
  active = r;
  $("result").hidden = false;
  write("title", names.get(r.audio_path) || r.audio_path.split("/").pop());
  write("candidate", r.ranking[0]?.raag || "No candidate");
  write("decision", r.decision.status.replaceAll("_", " "));
  write("tonic", r.tonic.hz ? r.tonic.hz.toFixed(1) + " Hz" : "Unavailable");
  write(
    "coverage",
    `${r.duration_s.toFixed(1)} seconds · ${r.usable_windows} usable windows · ${r.failed_windows.length} unusable windows · ${r.protected_for_learning ? "Protected evaluation source" : "Learning eligibility requires overlap screening"}`,
  );
  write("explanation", r.explanation);
  $("audio").src = "/api/audio/" + r.id;
  $("export").href = "/api/export/" + r.id;
  $("plot").src = "/api/plot/" + r.id;
  $("ranking").replaceChildren(
    ...r.ranking.slice(0, 8).map((x) => scoreRow(x.raag, x.score)),
  );
  $("features").replaceChildren();
  for (const e of r.feature_evidence) {
    const p = element(
      "p",
      e.feature +
        ": " +
        (e.score_change_when_removed >= 0 ? "+" : "") +
        e.score_change_when_removed.toFixed(3) +
        " score difference on ablation",
    );
    p.className = "muted";
    $("features").append(p);
  }
  $("references").replaceChildren();
  for (const ref of r.references) {
    const section = element("div", "");
    section.className = "reference";
    const player = document.createElement("audio");
    player.controls = true;
    player.preload = "none";
    player.src = "/api/reference/" + r.id + "/" + ref.index;
    section.append(
      element("strong", ref.raag),
      element(
        "p",
        ref.title +
          " · " +
          ref.start_s.toFixed(0) +
          "–" +
          ref.end_s.toFixed(0) +
          "s · similarity " +
          ref.similarity.toFixed(3),
      ),
      player,
    );
    $("references").append(section);
  }
  write("failures", JSON.stringify(r.failed_windows, null, 2));
  write(
    "review-context",
    "Reviewing: " + (names.get(r.audio_path) || r.audio_path.split("/").pop()),
  );
  $("start").value = 0;
  $("end").value = r.duration_s;
  $("stage").disabled = !$("enabled").checked;
  $("result").scrollIntoView({
    behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches
      ? "auto"
      : "smooth",
    block: "start",
  });
}
$("file").onchange = async () => {
  try {
    if (!$("file").files.length) return;
    const file = $("file").files[0];
    $("analyse").disabled = true;
    write("filename", "Uploading " + file.name + "…");
    const form = new FormData();
    form.append("audio", file);
    const r = await fetch("/api/upload", {
      method: "POST",
      headers: { "X-Meikural-Token": token },
      body: form,
    });
    const data = await r.json();
    if (!r.ok) throw Error(data.error);
    $("path").value = data.path;
    names.set(data.path, data.name);
    write("filename", data.name);
  } catch (e) {
    fail(e);
  } finally {
    $("analyse").disabled = false;
  }
};
$("analyse").onclick = async () => {
  try {
    if (!$("path").value.trim()) throw Error("Choose an audio file first");
    const r = await job(await api("/api/analyse", { path: $("path").value }));
    show(r);
    await refresh();
    write("progress", "Analysis complete.");
  } catch (e) {
    fail(e);
  }
};
$("refresh").onclick = () => refresh().catch(fail);
$("enabled").onchange = () =>
  api("/api/learning", { enabled: $("enabled").checked })
    .then(refresh)
    .catch(fail);
$("stage").onclick = async () => {
  try {
    if (!active) throw Error("Open an analysis first");
    await api("/api/feedback", {
      analysis_id: active.id,
      reviewer: $("reviewer").value,
      label_id: $("label").value,
      new_label: $("new-label").value,
      start_s: Number($("start").value),
      end_s: Number($("end").value),
      notes: $("notes").value,
    });
    await refresh();
    write(
      "learning-progress",
      "Correction staged. Model unchanged until an authorised candidate passes checks.",
    );
  } catch (e) {
    fail(e);
  }
};
$("consolidate").onclick = async () => {
  try {
    const ids = [...document.querySelectorAll(".feedback-id:checked")].map(
      (c) => c.value,
    );
    const r = await job(
      await api("/api/consolidate", {
        ids,
        reviewer: $("reviewer").value,
        authorised: $("authorise").checked,
      }),
    );
    $("authorise").checked = false;
    await refresh();
    write(
      "learning-progress",
      "Published " +
        r.id +
        " after regression checks. Reanalyse to see its predictions.",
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
    write("learning-progress", "Published version activated.");
  } catch (e) {
    fail(e);
  }
};
refresh().catch(fail);

$("withdraw").onclick = async () => {
  try {
    await api("/api/withdraw", {
      ids: [...document.querySelectorAll(".feedback-id:checked")].map(
        (c) => c.value,
      ),
      reviewer: $("reviewer").value,
      authorised: $("withdraw-auth").checked,
    });
    $("withdraw-auth").checked = false;
    await refresh();
    write("learning-progress", "Selected corrections withdrawn.");
  } catch (e) {
    fail(e);
  }
};
