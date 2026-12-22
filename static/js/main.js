const $ = (s) => document.querySelector(s);
async function jpost(url, body) {
  const r = await fetch(url, { method: "POST", body });
  let d = {}; try { d = await r.json(); } catch (e) { d = { message: "Server error." }; }
  return { ok: r.ok, data: d };
}
const esc = (t) => String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

/* ---------------- Dashboard ---------------- */
if ($("#drop")) {
  let blob = null, stream = null;
  const preview = $("#preview"), overlay = $("#overlay");
  const setStatus = (t, cls) => { const s = $("#status"); s.textContent = t; s.className = "pill " + (cls || ""); };

  fetch("/api/status").then((r) => r.json()).then((s) => {
    if (!s.model_ready) {
      const b = $("#banner"); b.hidden = false;
      b.innerHTML = "Model not trained yet. Go to <a href='/admin'><b>Admin</b></a> to add photos and train it.";
    }
  });

  function setImage(file) {
    if (!file) return;
    if (!/^image\/(jpeg|png|bmp|webp)$/.test(file.type)) { setStatus("Unsupported image format", "err"); return; }
    blob = file; preview.src = URL.createObjectURL(file);
    $("#stage").hidden = false; $("#go").disabled = false;
    overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
    $("#results").innerHTML = '<p class="muted">Ready. Press Identify Face.</p>'; setStatus("Image loaded");
  }
  $("#file").onchange = (e) => setImage(e.target.files[0]);
  const drop = $("#drop");
  ["dragover", "dragenter"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => setImage(e.dataTransfer.files[0]));

  $("#camBtn").onclick = async () => {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { setStatus("Webcam not supported in this browser", "warn"); return; }
    try { stream = await navigator.mediaDevices.getUserMedia({ video: true }); $("#video").srcObject = stream; $("#camBox").hidden = false; }
    catch (e) { setStatus("Camera permission denied or unavailable", "err"); }
  };
  const stopCam = () => { if (stream) stream.getTracks().forEach((t) => t.stop()); stream = null; $("#camBox").hidden = true; };
  $("#camOff").onclick = stopCam;
  $("#snap").onclick = () => {
    const v = $("#video"), c = document.createElement("canvas");
    c.width = v.videoWidth; c.height = v.videoHeight; c.getContext("2d").drawImage(v, 0, 0);
    c.toBlob((b) => { setImage(new File([b], "webcam.jpg", { type: "image/jpeg" })); stopCam(); }, "image/jpeg", 0.92);
  };

  function draw(faces) {
    overlay.width = preview.naturalWidth; overlay.height = preview.naturalHeight;
    const g = overlay.getContext("2d"); g.clearRect(0, 0, overlay.width, overlay.height);
    const lw = Math.max(3, overlay.width / 200); g.lineWidth = lw; g.font = `bold ${Math.max(16, overlay.width / 40)}px sans-serif`;
    faces.forEach((f) => {
      const [x, y, w, h] = [f.box[0] * overlay.width, f.box[1] * overlay.height, f.box[2] * overlay.width, f.box[3] * overlay.height];
      g.strokeStyle = f.known ? "#19c37d" : "#f5a524"; g.strokeRect(x, y, w, h);
      const label = f.name; const tw = g.measureText(label).width + 10, th = parseInt(g.font) + 8;
      g.fillStyle = g.strokeStyle; g.fillRect(x, Math.max(0, y - th), tw, th);
      g.fillStyle = "#000"; g.fillText(label, x + 5, Math.max(th - 6, y - 8));
    });
  }

  $("#go").onclick = async () => {
    if (!blob) return;
    $("#loading").hidden = false; $("#go").disabled = true; setStatus("Analysing...");
    const fd = new FormData(); fd.append("image", blob, blob.name || "image.jpg");
    let res;
    try { res = await jpost("/api/predict", fd); } catch (e) { res = { ok: false, data: { message: "Could not reach the server. Is run.bat still open?" } }; }
    $("#loading").hidden = true; $("#go").disabled = false;
    const d = res.data;
    if (!res.ok || d.status === "error" || d.status === "no_model") {
      setStatus(d.status === "no_model" ? "Model not trained" : "Error", "err");
      $("#results").innerHTML = `<p>${esc(d.message || d.error || "Something went wrong.")}</p>`; return;
    }
    if (d.status === "no_face") { setStatus("No face detected", "warn"); $("#results").innerHTML = `<p>${esc(d.message)}</p>`; draw([]); return; }
    draw(d.faces);
    setStatus(d.status === "ok" ? "Prediction completed successfully" : d.status === "multiple" ? "Multiple faces detected" : "Unknown person", d.status === "unknown" ? "warn" : "ok");
    $("#results").innerHTML = `<p>${esc(d.message)}</p>` + d.faces.map((f, i) => `<div class="res">
      ${i === 0 && d.reference_url ? `<img src="${d.reference_url}" alt="reference">` : ""}
      <div><b>${esc(f.name)}</b><br><span class="muted small">Similarity ${f.similarity.toFixed(3)} (threshold 0.363)${f.known ? "" : " &middot; closest: " + esc(f.closest)}</span></div></div>`).join("");
  };
  $("#reset").onclick = () => {
    blob = null; $("#file").value = ""; $("#stage").hidden = true; $("#go").disabled = true; stopCam();
    $("#results").innerHTML = '<p class="muted">Results appear here.</p>'; setStatus("Waiting for an image");
  };
}

/* ---------------- History ---------------- */
if ($("#clearHist")) $("#clearHist").onclick = async () => {
  if (!confirm("Delete all history and uploaded images?")) return;
  await jpost("/api/history/clear"); location.reload();
};

/* ---------------- Admin ---------------- */
if ($("#trainBtn")) {
  let timer = null;
  const paint = (s) => {
    $("#barIn").style.width = s.progress + "%"; $("#trainMsg").textContent = s.message;
    $("#trainBtn").disabled = s.running;
    if (!s.running && timer) { clearInterval(timer); timer = null; if (s.ok) setTimeout(() => location.reload(), 1200); }
  };
  const poll = () => fetch("/api/train/status").then((r) => r.json()).then(paint);
  $("#trainBtn").onclick = async () => {
    const r = await jpost("/api/train"); $("#trainMsg").textContent = r.data.message;
    if (r.ok && !timer) timer = setInterval(poll, 800);
  };
  poll();
  if ($("#dlBtn")) $("#dlBtn").onclick = async () => {
    $("#dlBtn").disabled = true; $("#dlBtn").textContent = "Downloading...";
    const r = await jpost("/api/download-weights"); alert(r.data.message); location.reload();
  };
  $("#upForm").onsubmit = async (e) => {
    e.preventDefault(); $("#upMsg").textContent = "Uploading...";
    const r = await jpost("/api/dataset/upload", new FormData(e.target)); $("#upMsg").textContent = r.data.message;
    if (r.ok) setTimeout(() => location.reload(), 1200);
  };
}
