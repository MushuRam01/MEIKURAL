let current = null;
let currentJob = null;
const el = (id) => document.getElementById(id);
async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { "X-Meikural-Token": window.v3Token, ...options.headers },
  });
  const value = await response.json();
  if (!response.ok) throw Error(value.error || response.statusText);
  return value;
}
const post = (path, value) =>
  api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(value),
  });
function message(error) {
  el("progress").textContent = error.message;
}
async function refresh() {
  const s = await api("/api/state");
  el("state").textContent = s.model_ready
    ? `${s.version} · ${s.classes} concepts · ${s.smoke_model ? "mechanics fixture" : "trained research model"}`
    : "V3 is ready for preparation and training. No trained V3 release is active.";
  el("enabled").checked = s.learning.enabled;
  el("llmState").textContent = s.llm_service?.status === "ready"
    ? `Local reasoning ready · ${s.llm_service.model}`
    : "Local reasoning unavailable. Start Studio with scripts/studio.sh; deterministic evidence remains available.";
  el("saved").replaceChildren(
    new Option("Choose an analysis", ""),
    ...s.analyses.map((r) => new Option(r.summary, r.analysis_id)),
  );
  el("releases").replaceChildren(
    ...s.learning.releases.map((r) => {
      const li = document.createElement("li");
      li.textContent = r.id;
      const b = document.createElement("button");
      b.textContent = "Activate this previous release";
      b.onclick = () =>
        post("/api/rollback", {
          release_id: r.id,
          reviewer: el("reviewer").value,
          authorised: true,
        })
          .then(refresh)
          .catch(message);
      li.append(b);
      return li;
    }),
  );
}
async function show(id) {
  current = await api(`/api/analyses/${id}`);
  el("result").hidden = false;
  el("inspectEnd").value = current.duration_s.toFixed(2);
  el("geometryPlot").hidden = true;
  el("geometryResult").textContent = "";
  el("summary").textContent = current.explanation.summary;
  el("decision").textContent =
    `Decision: ${current.decision.state}. ${current.decision.reasons.join(" ")}`;
  el("player").src = `/api/audio/${id}`;
  el("export").href = `/api/analyses/${id}`;
  el("ranking").replaceChildren(
    ...current.ranking.slice(0, 10).map((r) => {
      const li = document.createElement("li");
      li.textContent = `${r.display_name}: ${r.comparative_score.toFixed(3)} · ${r.training_parent_groups} training parents`;
      return li;
    }),
  );
  el("evidence").replaceChildren(
    ...current.evidence.slice(0, 40).map((r) => {
      const li = document.createElement("li");
      li.textContent = `${r.measurement}: ${r.value ?? "unavailable"} ${r.units ?? ""}`;
      if (r.units === "cosine") {
        const audio = document.createElement("audio");
        audio.controls = true;
        audio.preload = "none";
        audio.src = `/api/analyses/${id}/references/${encodeURIComponent(r.source_id)}`;
        li.append(audio);
      }
      return li;
    }),
  );
  el("limitations").textContent = current.explanation.limitations.join(" · ");
  await drawContour(id);
}
async function poll(id, callback) {
  currentJob = id;
  for (;;) {
    const job = await api(`/api/jobs/${id}`);
    el("progress").textContent = job.progress || job.state;
    if (job.state === "failed") throw Error(job.error);
    if (job.state === "cancelled") throw Error("Analysis cancelled");
    if (job.state === "complete") {
      await callback(job.result);
      await refresh();
      return;
    }
    await new Promise((resolve) => setTimeout(resolve, 1000));
  }
}
el("upload").onsubmit = async (e) => {
  e.preventDefault();
  try {
    const data = new FormData();
    data.append("audio", el("audio").files[0]);
    const job = await api("/api/analyses", { method: "POST", body: data });
    await poll(job.job_id, (r) => show(r.analysis_id));
  } catch (error) {
    message(error);
  }
};
el("saved").onchange = () => {
  if (el("saved").value) show(el("saved").value).catch(message);
};
el("question").onsubmit = async (e) => {
  e.preventDefault();
  try {
    const job = await post(`/api/analyses/${current.analysis_id}/questions`, {
      question: el("questionText").value,
      use_llm: el("useLlm").checked,
    });
    await poll(job.job_id, (r) => {
      el("answer").textContent =
        `${r.mode}\n${r.answer.summary}\n${r.answer.claims.map(c => c.text).join("\n")}\n${r.reason || ""}`;
      el("toolTrace").textContent = JSON.stringify({claims: r.answer.claims, trace: r.trace}, null, 2);
    });
  } catch (error) {
    message(error);
  }
};
el("inspect").onsubmit = async (event) => {
  event.preventDefault();
  try {
    if (!current) throw Error("Open an analysis first");
    const args = {view: el("inspectView").value, start_s: Number(el("inspectStart").value),
      end_s: Number(el("inspectEnd").value), limit: 5,
      dimensions: [Number(el("dimensionX").value), Number(el("dimensionY").value)]};
    el("inspectStatus").textContent = "Inspecting…";
    const result = await post(`/api/analyses/${current.analysis_id}/inspect`, args);
    el("geometryResult").textContent = JSON.stringify(result.data || result, null, 2);
    el("inspectStatus").textContent = result.status === "ok" ? "Evidence ready" : result.error_code;
    el("geometryPlot").hidden = !["pca", "dimensions", "spectrogram"].includes(args.view) || result.status !== "ok";
    if (!el("geometryPlot").hidden) {
      const params = new URLSearchParams({view: args.view, start_s: args.start_s, end_s: args.end_s,
        x: args.dimensions[0], y: args.dimensions[1]});
      el("geometryPlot").src = `/api/analyses/${current.analysis_id}/plot?${params}`;
    }
  } catch (error) { el("inspectStatus").textContent = error.message; }
};
el("enabled").onchange = () =>
  post("/api/learning", { enabled: el("enabled").checked })
    .then(refresh)
    .catch(message);
el("review").onsubmit = async (e) => {
  e.preventDefault();
  try {
    if (!current) throw Error("Open an analysis first");
    const r = await post("/api/reviews", {
      analysis_id: current.analysis_id,
      reviewer: el("reviewer").value,
      label_id: el("label").value || null,
      new_label: el("newLabel").value,
    });
    el("feedback").textContent = `Staged ${r.feedback_id}`;
    el("feedbackIds").value = r.feedback_id;
  } catch (error) {
    message(error);
  }
};
el("consolidate").onsubmit = async (e) => {
  e.preventDefault();
  try {
    const job = await post("/api/consolidations", {
      ids: el("feedbackIds")
        .value.split(",")
        .map((x) => x.trim())
        .filter(Boolean),
      reviewer: el("reviewer").value,
      authorised: el("authorised").checked,
    });
    await poll(job.job_id, (r) => {
      el("feedback").textContent = `Activated ${r.version}`;
    });
  } catch (error) {
    message(error);
  }
};
refresh().catch(message);

async function drawContour(id) {
  const r = await api(`/api/analyses/${id}/contour`);
  const canvas = el("contour"),
    ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const valid = r.pitch_hz.filter((v) => v > 0),
    maximum = Math.max(300, ...valid);
  ctx.strokeStyle = "#285b59";
  ctx.beginPath();
  let pen = false;
  for (let i = 0; i < r.time_s.length; i++) {
    const pitch = r.pitch_hz[i];
    if (pitch <= 0) {
      pen = false;
      continue;
    }
    const x = 40 + ((canvas.width - 55) * r.time_s[i]) / current.duration_s,
      y = canvas.height - 25 - ((canvas.height - 45) * pitch) / maximum;
    if (pen) ctx.lineTo(x, y);
    else ctx.moveTo(x, y);
    pen = true;
  }
  ctx.stroke();
  ctx.fillStyle = "#20323a";
  ctx.fillText(`${maximum.toFixed(0)} Hz`, 0, 15);
  ctx.fillText("0 s", 40, canvas.height - 5);
  ctx.fillText(
    `${current.duration_s.toFixed(0)} s`,
    canvas.width - 60,
    canvas.height - 5,
  );
  el("tonic").textContent = r.tonic_candidates.length
    ? "Estimated Sa hypotheses: " +
      r.tonic_candidates
        .map(
          (c) =>
            `${c.hz.toFixed(1)} Hz (context agreement ${c.support.toFixed(2)}, uncalibrated)`,
        )
        .join(" · ")
    : "Sa estimate unavailable";
  canvas.onclick = (event) => {
    const box = canvas.getBoundingClientRect();
    el("player").currentTime = Math.max(
      0,
      Math.min(
        current.duration_s,
        ((event.clientX - box.left) / box.width) * current.duration_s,
      ),
    );
  };
}
el("cancel").onclick = () => {
  if (currentJob) post(`/api/jobs/${currentJob}/cancel`, {}).catch(message);
};
el("observe").onclick = () => {
  if (current)
    post("/api/discovery/observations", { analysis_id: current.analysis_id })
      .then((r) => {
        el("discovery").textContent = r.status;
      })
      .catch(message);
};
