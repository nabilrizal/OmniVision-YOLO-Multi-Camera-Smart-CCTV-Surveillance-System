let streams = {};
let selectedStreamId = null;
let statusInterval = null;

// ROI State
let isDrawingROI = false;
let roisNormalized = [];
let currentROI = [];
let currentMousePos = null;

const videoGrid = document.getElementById('video_grid');
const selCamCard = document.getElementById('selected-cam-card');
const selStatsCard = document.getElementById('selected-stats-card');

document.addEventListener('DOMContentLoaded', () => {
    fetchStreams();
    fetchModels();
    fetchGlobalConfig();
    statusInterval = setInterval(fetchStreams, 2000);
});

async function fetchGlobalConfig() {
    try {
        const res = await fetch('/api/global_config');
        const data = await res.json();
        if (data.filter_classes) {
            document.querySelectorAll('.global-filter-cb').forEach(cb => {
                cb.checked = data.filter_classes.includes(parseInt(cb.value));
            });
        }
        if (data.auto_enhance !== undefined) {
            const cb = document.getElementById('global_auto_enhance');
            if (cb) cb.checked = data.auto_enhance;
        }
    } catch (e) { console.error('Error fetching global config:', e); }
}

async function updateGlobalEnhance(enabled) {
    try {
        await fetch('/api/global_config', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ auto_enhance: enabled })
        });
    } catch (e) { console.error('Error updating global enhance:', e); }
}

async function updateGlobalFilter() {
    const selected = [];
    document.querySelectorAll('.global-filter-cb:checked').forEach(cb => {
        selected.push(parseInt(cb.value));
    });
    
    // Pass -1 if empty so YOLO doesn't detect all classes when none are selected
    if (selected.length === 0) {
        selected.push(-1);
    }

    try {
        await fetch('/api/global_config', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ filter_classes: selected })
        });
        alert('Global filter applied successfully!');
    } catch (e) { console.error('Error updating global config:', e); }
}

async function fetchStreams() {
    try {
        const response = await fetch('/api/streams');
        const data = await response.json();
        
        const newStreams = data.streams || {};
        
        // Remove old streams
        for (const s_id in streams) {
            if (!newStreams[s_id]) {
                const el = document.getElementById(`cam_${s_id}`);
                if (el) el.remove();
                if (selectedStreamId === s_id) deselectStream();
            }
        }
        
        streams = newStreams;
        let totalDets = 0;
        
        // Update or create DOM elements
        for (const [s_id, ctx] of Object.entries(streams)) {
            totalDets += ctx.stats.total_detections;
            
            let el = document.getElementById(`cam_${s_id}`);
            if (!el) {
                el = createVideoElement(s_id, ctx);
                videoGrid.appendChild(el);
            }
            
            // Sync status
            const img = el.querySelector('img');
            const btnPlay = el.querySelector('.btn-play');
            const btnStop = el.querySelector('.btn-stop');
            
            if (ctx.is_streaming) {
                if (img.src.indexOf('/video_feed') === -1) {
                    img.src = `/video_feed/${s_id}?t=${new Date().getTime()}`;
                    img.style.display = 'block';
                }
                btnPlay.style.display = 'none';
                btnStop.style.display = 'inline-block';
            } else {
                img.src = '';
                img.style.display = 'none';
                btnPlay.style.display = 'inline-block';
                btnStop.style.display = 'none';
            }
            
            if (selectedStreamId === s_id) {
                updateStats(ctx.stats);
            }
        }
        
        document.getElementById('header-total').textContent = totalDets;
        
    } catch (error) {
        console.error('Error fetching streams:', error);
    }
}

function createVideoElement(s_id, ctx) {
    const div = document.createElement('div');
    div.className = 'video-item';
    div.id = `cam_${s_id}`;
    div.onclick = (e) => {
        // Prevent selection if clicking buttons
        if(e.target.tagName.toLowerCase() === 'button') return;
        if(selectedStreamId !== s_id) {
            selectStream(s_id);
        }
    };
    
    div.innerHTML = `
        <div class="video-title">${ctx.name}</div>
        <div class="video-actions">
            <button class="btn btn-primary btn-small" onclick="toggleFullscreen('${s_id}')">⛶</button>
            <button class="btn btn-primary btn-small btn-play" onclick="startStream('${s_id}')">▶</button>
            <button class="btn btn-danger btn-small btn-stop" onclick="stopStream('${s_id}')" style="display:none;">⏹</button>
            <button class="btn btn-danger btn-small" onclick="deleteStream('${s_id}')">X</button>
        </div>
        <img src="" style="display:none;">
        <canvas id="roi_canvas_${s_id}"></canvas>
    `;
    
    // Playwright interaction hooks
    div.addEventListener('click', (e) => handleVideoInteraction(e, s_id, 'click'));
    div.addEventListener('wheel', (e) => { e.preventDefault(); handleVideoInteraction(e, s_id, 'scroll'); }, { passive: false });
    
    return div;
}

function selectStream(s_id) {
    if (selectedStreamId) {
        const oldEl = document.getElementById(`cam_${selectedStreamId}`);
        if (oldEl) oldEl.classList.remove('active');
    }
    selectedStreamId = s_id;
    const el = document.getElementById(`cam_${s_id}`);
    if (el) el.classList.add('active');
    
    const ctx = streams[s_id];
    if (!ctx) return;
    
    selCamCard.style.display = 'block';
    selStatsCard.style.display = 'block';
    document.getElementById('sel_cam_name').textContent = ctx.name;
    document.getElementById('stat_cam_name').textContent = ctx.name;
    
    // Sync Config UI
    document.getElementById('task_mode').value = ctx.task_mode || 'detect';
    document.getElementById('model_select').value = ctx.model_name || '';
    document.getElementById('tracker_select').value = ctx.tracker_type;
    document.getElementById('use_scraper').checked = ctx.use_scraper;
    document.getElementById('auto_screenshot').checked = ctx.auto_screenshot;
    document.getElementById('use_roi').checked = ctx.use_roi;
    document.getElementById('conf_slider').value = ctx.conf_threshold;
    document.getElementById('conf_val').textContent = ctx.conf_threshold;
    
    const trafficJamCb = document.getElementById('detect_traffic_jam');
    if (trafficJamCb) trafficJamCb.checked = ctx.detect_traffic_jam || false;

    const setVal = (id, value) => {
        const el = document.getElementById(id);
        if (el) el.value = value;
    };
    setVal('m_per_px', ctx.m_per_px || '');
    setVal('speed_filter', ctx.speed_filter || 'ema');
    setVal('speed_filter_tau', ctx.speed_filter_tau || 0.5);
    setVal('speed_filter_cutoff', ctx.speed_filter_cutoff || 1.0);
    setVal('speed_filter_fs', ctx.speed_filter_fs || 20.0);
    setVal('traffic_debounce_s', ctx.traffic_debounce_s || 2.0);
    const speedLogCb = document.getElementById('enable_speed_log');
    if (speedLogCb) speedLogCb.checked = ctx.enable_speed_log !== false;
    const trafficLogCb = document.getElementById('enable_traffic_log');
    if (trafficLogCb) trafficLogCb.checked = ctx.enable_traffic_log !== false;
    
    const speedControl = document.getElementById('speed_bale_padi_control');
    const speedCb = document.getElementById('detect_speed_bale_padi');
    const speedLbl = document.getElementById('lbl_detect_speed');
    
    speedControl.style.display = 'flex';
    if (ctx.name === 'Simpang Bale Padi') {
        speedCb.disabled = false;
        speedCb.checked = ctx.detect_speed_bale_padi || false;
        speedLbl.textContent = 'Speed Detection (Bale Padi)';
        speedLbl.style.opacity = '1';
    } else {
        speedCb.disabled = true;
        speedCb.checked = false;
        speedLbl.textContent = 'Speed Detection (Coming soon)';
        speedLbl.style.opacity = '0.5';
    }
    
    const roiControls = document.getElementById('roi_controls');
    roiControls.style.display = ctx.use_roi ? 'block' : 'none';
    
    roisNormalized = (ctx.roi_normalized || []).map(poly => poly.map(pt => ({x: pt[0], y: pt[1]})));
    isDrawingROI = false;
    currentROI = [];
    document.getElementById('btn_draw_roi').textContent = '✏️ Draw ROI';
    document.getElementById('btn_draw_roi').classList.replace('btn-success', 'btn-primary');
    
    setupCanvasEvents(s_id);
    drawROIOnCanvas(s_id);
    updateStats(ctx.stats);
}

function deselectStream() {
    selectedStreamId = null;
    selCamCard.style.display = 'none';
    selStatsCard.style.display = 'none';
}

async function addCamera() {
    const name = document.getElementById('new_cam_name').value || 'Camera';
    const url = document.getElementById('new_cam_url').value;
    if (!url) return alert('Enter URL');
    
    try {
        const res = await fetch('/api/streams', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ name: name, cctv_url: url })
        });
        const data = await res.json();
        if (data.status === 'success') {
            document.getElementById('new_cam_name').value = '';
            document.getElementById('new_cam_url').value = '';
            fetchStreams();
        }
    } catch (e) { console.error(e); }
}

async function startStream(s_id) {
    try {
        await fetch(`/api/start_stream/${s_id}`, { method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}' });
        fetchStreams();
    } catch (e) { console.error(e); }
}

async function stopStream(s_id) {
    try {
        await fetch(`/api/stop_stream/${s_id}`, { method: 'POST' });
        fetchStreams();
    } catch (e) { console.error(e); }
}

async function deleteStream(s_id) {
    if (!confirm('Remove this camera?')) return;
    try {
        await fetch(`/api/streams/${s_id}`, { method: 'DELETE' });
        fetchStreams();
    } catch (e) { console.error(e); }
}

async function updateSelectedConfig(key, value) {
    if (!selectedStreamId) return;
    const payload = {};
    payload[key] = value;
    try {
        await fetch(`/api/config/${selectedStreamId}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        fetchStreams();
    } catch (e) { console.error(e); }
}

async function changeTracker(val) { updateSelectedConfig('tracker_type', val); }

async function changeROIEnabled(enabled) {
    updateSelectedConfig('use_roi', enabled);
    const roiControls = document.getElementById('roi_controls');
    roiControls.style.display = enabled ? 'block' : 'none';
    
    if (!enabled && isDrawingROI) {
        toggleDrawROI(); // disable drawing mode
    }
    
    // Update local state and redraw immediately
    if (selectedStreamId && streams[selectedStreamId]) {
        streams[selectedStreamId].use_roi = enabled;
        drawROIOnCanvas(selectedStreamId);
    }
}

// ----- Model & Task Globals -----
async function fetchModels() {
    try {
        const res = await fetch('/api/models');
        const data = await res.json();
        const select = document.getElementById('model_select');
        const currentTask = document.getElementById('task_mode') ? document.getElementById('task_mode').value : 'detect';
        const currentModel = document.getElementById('model_select') ? document.getElementById('model_select').value : '';
        
        select.innerHTML = '<option value="">Select a model...</option>';
        data.models.forEach(model => {
            let modelTask = 'detect';
            if (model.includes('-seg')) modelTask = 'segment';
            else if (model.includes('-cls')) modelTask = 'classify';
            else if (model.includes('-pose')) modelTask = 'pose';
            
            const isCustom = !model.startsWith('yolo');
            if (modelTask === currentTask || isCustom) {
                const option = document.createElement('option');
                option.value = model;
                option.textContent = model;
                if (model === currentModel) option.selected = true;
                select.appendChild(option);
            }
        });
    } catch (e) { console.error(e); }
}

async function changeModel(modelName) {
    if (!modelName || !selectedStreamId) return;
    try {
        const res = await fetch(`/api/change_model/${selectedStreamId}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ model_name: modelName })
        });
        if ((await res.json()).status === 'success') {
            fetchStreams();
            fetchModels();
        }
    } catch (e) { console.error(e); }
}

async function changeTaskMode(mode) {
    if (!mode || !selectedStreamId) return;
    try {
        const res = await fetch(`/api/change_task/${selectedStreamId}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ task_mode: mode })
        });
        if ((await res.json()).status === 'success') {
            fetchStreams();
            fetchModels();
        }
    } catch (e) { console.error(e); }
}

// ----- UI Updates -----
function updateStats(stats) {
    const container = document.getElementById('stats-container');
    container.innerHTML = '';
    if (!stats) return;
    addStatBox('Current Hour', `${stats.current_hour}:00`);
    if (stats.speed_unit === 'kmh') {
        addStatBox('Avg Speed', `${(stats.avg_speed_kmh || 0).toFixed(1)} km/h`);
    } else if (stats.avg_speed_px_s) {
        addStatBox('Avg Speed', `${(stats.avg_speed_px_s || 0).toFixed(1)} px/s`);
    }
    if (stats.traffic_status && stats.traffic_status !== 'Tidak Aktif') {
        addStatBox('Traffic Status', stats.traffic_status);
        addStatBox('Vehicles Count', stats.current_vehicle_count);
    }
    if (stats.class_counts) {
        for (const [cls, count] of Object.entries(stats.class_counts)) {
            addStatBox(cls, count);
        }
    }
}

function addStatBox(title, value) {
    const container = document.getElementById('stats-container');
    const box = document.createElement('div');
    box.className = 'stat-box';
    box.innerHTML = `<span class="title">${title}</span><span class="num">${value}</span>`;
    container.appendChild(box);
}

// ----- Interactions -----
async function handleVideoInteraction(e, s_id, type) {
    if (isDrawingROI) return;
    const ctx = streams[s_id];
    if (!ctx || !ctx.is_streaming || !ctx.use_scraper) return;
    
    const el = document.getElementById(`cam_${s_id}`);
    const rect = el.getBoundingClientRect();
    const scaleX = 1280 / rect.width;
    const scaleY = 720 / rect.height;
    
    let payload = { type: type };
    if (type === 'click') {
        payload.x = Math.round((e.clientX - rect.left) * scaleX);
        payload.y = Math.round((e.clientY - rect.top) * scaleY);
    } else if (type === 'scroll') {
        payload.deltaY = e.deltaY;
    }
    
    try {
        await fetch(`/api/interact/${s_id}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
    } catch (err) { console.error(err); }
}

// ----- ROI -----
function setupCanvasEvents(s_id) {
    const canvas = document.getElementById(`roi_canvas_${s_id}`);
    if (!canvas) return;
    
    // Clear old listeners by cloning
    const newCanvas = canvas.cloneNode(true);
    canvas.parentNode.replaceChild(newCanvas, canvas);
    
    newCanvas.addEventListener('mousemove', (e) => {
        if (!isDrawingROI || selectedStreamId !== s_id) return;
        const rect = newCanvas.getBoundingClientRect();
        currentMousePos = { x: (e.clientX - rect.left)/rect.width, y: (e.clientY - rect.top)/rect.height };
        drawROIOnCanvas(s_id);
    });

    newCanvas.addEventListener('click', (e) => {
        if (!isDrawingROI || selectedStreamId !== s_id) return;
        const rect = newCanvas.getBoundingClientRect();
        currentROI.push({ x: (e.clientX - rect.left)/rect.width, y: (e.clientY - rect.top)/rect.height });
        drawROIOnCanvas(s_id);
    });

    newCanvas.addEventListener('dblclick', (e) => {
        if (!isDrawingROI || selectedStreamId !== s_id) return;
        e.preventDefault();
        if (currentROI.length > 0) currentROI.pop();
        if (currentROI.length >= 3) roisNormalized.push([...currentROI]);
        currentROI = [];
        currentMousePos = null;
        drawROIOnCanvas(s_id);
    });
}

function toggleDrawROI() {
    isDrawingROI = !isDrawingROI;
    const btn = document.getElementById('btn_draw_roi');
    if (isDrawingROI) {
        btn.textContent = '💾 Save ROI';
        btn.classList.replace('btn-primary', 'btn-success');
        currentROI = [];
        drawROIOnCanvas(selectedStreamId);
    } else {
        btn.textContent = '✏️ Draw ROI';
        btn.classList.replace('btn-success', 'btn-primary');
        if (currentROI.length >= 3) roisNormalized.push([...currentROI]);
        currentROI = [];
        saveROIPoints();
    }
}

function clearROI() {
    roisNormalized = [];
    currentROI = [];
    if (!isDrawingROI) saveROIPoints();
    else drawROIOnCanvas(selectedStreamId);
}

async function saveROIPoints() {
    if (!selectedStreamId) return;
    const dataToSend = roisNormalized.map(poly => poly.map(pt => [pt.x, pt.y]));
    try {
        await fetch(`/api/config/${selectedStreamId}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ roi_normalized: dataToSend })
        });
        drawROIOnCanvas(selectedStreamId);
    } catch (e) { console.error(e); }
}

function drawROIOnCanvas(s_id) {
    if (!s_id) return;
    const canvas = document.getElementById(`roi_canvas_${s_id}`);
    const img = canvas.parentElement.querySelector('img');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    
    canvas.width = canvas.offsetWidth || 640;
    canvas.height = canvas.offsetHeight || 360;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    // Check if ROI is enabled for this stream
    let isRoiEnabled = false;
    if (selectedStreamId === s_id) {
        const checkbox = document.getElementById('use_roi');
        isRoiEnabled = checkbox ? checkbox.checked : false;
    } else {
        isRoiEnabled = streams[s_id] && streams[s_id].use_roi;
    }
    
    if (!isRoiEnabled) return;
    
    const streamRois = (selectedStreamId === s_id) ? roisNormalized : (streams[s_id]?.roi_normalized || []).map(poly => poly.map(pt => ({x: pt[0], y: pt[1]})));
    
    streamRois.forEach(poly => {
        if (poly.length === 0) return;
        ctx.beginPath();
        ctx.strokeStyle = 'rgba(255, 0, 0, 0.8)';
        ctx.lineWidth = 3;
        ctx.fillStyle = 'rgba(255, 0, 0, 0.2)';
        
        poly.forEach((pt, i) => {
            const px = pt.x * canvas.width;
            const py = pt.y * canvas.height;
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
        });
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
    });

    if (selectedStreamId === s_id && isDrawingROI && currentROI.length > 0) {
        ctx.beginPath();
        ctx.strokeStyle = 'rgba(255, 0, 0, 0.8)';
        ctx.lineWidth = 3;
        
        currentROI.forEach((pt, i) => {
            const px = pt.x * canvas.width;
            const py = pt.y * canvas.height;
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
        });

        if (currentMousePos) {
            ctx.lineTo(currentMousePos.x * canvas.width, currentMousePos.y * canvas.height);
        }
        ctx.stroke();
        
        currentROI.forEach(pt => {
            const px = pt.x * canvas.width;
            const py = pt.y * canvas.height;
            ctx.beginPath();
            ctx.arc(px, py, 5, 0, Math.PI * 2);
            ctx.fillStyle = 'white';
            ctx.fill();
            ctx.stroke();
        });
    }
}

window.addEventListener('resize', () => {
    if (selectedStreamId) drawROIOnCanvas(selectedStreamId);
});

function toggleFullscreen(s_id) {
    const el = document.getElementById(`cam_${s_id}`);
    if (el) {
        el.classList.toggle('fullscreen');
        drawROIOnCanvas(s_id);
    }
}
