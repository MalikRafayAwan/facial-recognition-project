
// ========================================
// FaceLens AI - Frontend Logic
// ========================================

const API = window.location.origin;
const $ = (id) => document.getElementById(id);

let selectedImage = null;
let cameraStream = null;
let cameraTimer = null;
let videoTimer = null;
let cameraBusy = false;
let videoBusy = false;
let galleryData = [];
let imageURL = null;
let videoURL = null;
const selection = [];
let nextPhotoNumber = 1;
let checkingPhotos = false;
let savingPhotos = false;
let activeBurst = null;
let toastTimer;
let latestScan;

// ========================================
// Navigation
// ========================================

const pageTitles = {
    dashboard: "Dashboard",
    image: "Image Recognition",
    video: "Video Recognition",
    webcam: "Live Recognition",
    enrollment: "Enroll Person",
    gallery: "Face Gallery"
};

const compact = matchMedia("(max-width: 960px)");
function setMenu(open) {
    document.body.classList.toggle("menu-open", open);
    $("closeMenu").hidden = !open;
    document.querySelector("main").inert = open;
    $("menuToggle").setAttribute("aria-expanded",
        compact.matches ? open : !document.body.classList.contains("collapsed"));
    if (open) document.querySelector(".nav-link.active").focus();
}
$("menuToggle").onclick = () => {
    if (!compact.matches) document.body.classList.toggle("collapsed");
    setMenu(compact.matches);
};
$("closeMenu").onclick = () => {
    setMenu(false);
    $("menuToggle").focus();
};
compact.addEventListener("change", () => setMenu(false));

function showPage(page) {
    if (!Object.hasOwn(pageTitles, page)) page = "dashboard";
    if (page !== "webcam") stopCamera();
    if (page !== "enrollment") stopBurst();
    if (page !== "video") stopVideo();
    setMenu(false);
    document.querySelectorAll(".page").forEach(section => {
        section.classList.toggle("active", section.id === page);
    });
    document.querySelectorAll(".nav-link").forEach(button => {
        const active = button.dataset.page === page;
        button.classList.toggle("active", active);
        if (active) button.setAttribute("aria-current", "page");
        else button.removeAttribute("aria-current");
    });
    $("pageTitle").textContent = pageTitles[page];
    document.title = pageTitles[page] + " · FaceLens AI";
    if (document.activeElement !== document.body) $("pageTitle").focus({preventScroll:true});
    window.scrollTo(0,0);
    if (page === "gallery" || page === "dashboard") {
        loadGallery().catch(() => notify("Could not load the gallery. Check the local server.", true));
    }
}

function navigate(page) {
    if (location.hash === "#" + page) showPage(page);
    else location.hash = page;
}
window.addEventListener("hashchange", () => showPage(location.hash.slice(1)));
document.querySelectorAll("[data-page], [data-target]").forEach(button => {
    button.onclick = () => navigate(button.dataset.page || button.dataset.target);
});

document.body.classList.toggle("light-mode", localStorage.getItem("theme") === "light");
$("themeToggle").onclick = () => {
    const light = document.body.classList.toggle("light-mode");
    localStorage.setItem("theme", light ? "light" : "dark");
};
$("fullscreen").hidden = !document.fullscreenEnabled;
$("fullscreen").onclick = async () => {
    try {
        if (document.fullscreenElement) await document.exitFullscreen();
        else await document.documentElement.requestFullscreen();
    } catch {
        notify("Full screen is unavailable in this browser.", true);
    }
};
document.addEventListener("fullscreenchange", () => {
    $("fullscreen").title = document.fullscreenElement ? "Exit full screen" : "Enter full screen";
    $("fullscreen").setAttribute("aria-label", $("fullscreen").title);
});

$("help").title = "Help & shortcuts";
$("help").onclick = () => {
    setMenu(false);
    $("guide").showModal();
};
const shortcuts = Object.keys(pageTitles);
shortcuts.forEach((key, index) => {
    const row = document.createElement("div");
    const keycap = document.createElement("kbd");
    keycap.textContent = index + 1;
    row.append(pageTitles[key], keycap);
    $("shortcuts").append(row);
});
document.addEventListener("keydown", event => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.repeat ||
        document.querySelector("dialog[open]") || event.target.matches("input, textarea")) return;
    if (event.key === "Escape" && !$("closeMenu").hidden) $("closeMenu").click();
    if (event.key === "?") $("help").click();
    if (/^[1-6]$/.test(event.key)) navigate(shortcuts[Number(event.key) - 1]);
});

// Decorative contour ribbons, separate from the measured values.
document.querySelectorAll(".ribbon").forEach((node, index) => {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 120 52");
    for (let j = 0; j < 15; j++) {
        const path = document.createElementNS(svg.namespaceURI, "path");
        const crest = [18, 5, 28, 10][index];
        path.setAttribute("d", `M0 ${40-j} C35 ${55-j*4} 50 ${crest+j*4} 78 ${23+j} S108 ${4+j*3} 126 ${9+j*2}`);
        path.setAttribute("stroke", "currentColor");
        path.setAttribute("fill", "none");
        path.setAttribute("stroke-width", ".85");
        path.setAttribute("opacity", .9-j*.05);
        svg.appendChild(path);
    }
    node.appendChild(svg);
});

function showPreview(id, visible) {
    $(id+"Dropzone").hidden = visible;
    $(id+"Container").hidden = !visible;
    $(id).querySelector(".controls").hidden = !visible;
    if (visible) window.scrollTo(0, 0);
}

// ========================================
// Toast Notifications
// ========================================

function notify(message, error = false) {
    const toast = $("toast");

    clearTimeout(toastTimer);

    toast.textContent = message;
    toast.classList.toggle("error", error);
    toast.hidden = false;

    toastTimer = setTimeout(() => {
        toast.hidden = true;
    }, 4000);
}

// ========================================
// Backend API
// ========================================

async function request(endpoint, options = {}) {
    if (location.protocol === "file:") {
        throw new Error("Open FaceLens through the local backend server.");
    }

    const response = await fetch(API + endpoint, options);
    const data = await response.json();

    if (!response.ok) {
        const message = typeof data.detail === "string"
            ? data.detail
            : JSON.stringify(data.detail || "Request failed.");

        const error = new Error(message);
        error.photoErrors = data.detail?.photos;
        throw error;
    }

    return data;
}

async function checkBackend() {
    try {
        const data = await request("/health");

        $("serverStatus").textContent = "System online";
        $("statusDot").className = "status-dot online";
        const legacy = !data.photo_deletion && ["8001", "8002"].includes(location.port);
        $("legacyServer").hidden = !legacy;
        document.body.classList.toggle("legacy-server", legacy);
        if (!cameraStream) $("galleryHint").hidden = data.gallery_size !== 0;
        $("liveLimit").textContent = formatDistance(data.identification_threshold);
        $("confidenceSource").textContent = data.confidence_max_gallery
            ? `Confidence estimates whether the nearest profile is correct. It uses LFW data with 50% enrolled queries and supports up to ${data.confidence_max_gallery} profiles. Webcam results may vary.`
            : "";
        $("confidenceSource").hidden = !data.confidence_max_gallery;

        $("modelName").textContent = data.model === "FaceNetV3" ? "FaceNet V3" : data.model;
        $("modelInfo").textContent = data.device.toUpperCase() + " · " + data.embedding_size + "D model";
        const accuracy =
            data.validation_accuracy ??
            data.val_accuracy;

        if (accuracy != null && Number.isFinite(Number(accuracy))) {
            const value = Number(accuracy);
            const percent = value <= 1 ? value * 100 : value;

            $("modelAccuracy").textContent =
                percent.toFixed(2) + "%";
        }

    } catch (error) {
        $("serverStatus").textContent = "System offline";
        $("statusDot").className = "status-dot offline";
    }
}

async function recognize(file) {
    const formData = new FormData();

    formData.append("file", file);

    const start = performance.now();

    try {
        const data = await request("/image", {
            method: "POST",
            body: formData
        });

        data.client_latency_ms = performance.now() - start;

        return data;

    } catch (error) {
        if (/no face/i.test(error.message)) {
            return {
                faces: [],
                client_latency_ms: performance.now() - start
            };
        }

        throw error;
    }
}

// ========================================
// Recognition Results
// ========================================

function getFaces(data) {
    return Array.isArray(data)
        ? data
        : data.faces || data.results || [];
}

function formatDistance(value) {
    return Number.isFinite(value) ? value.toFixed(4) : "—";
}

function formatConfidence(value) {
    if (!Number.isFinite(value)) return "—";
    if (value < .01) return "<1%";
    if (value > .99) return ">99%";
    return Math.round(value * 100) + "%";
}

function resetLive(message) {
    $("webcamResults").replaceChildren();
    $("liveSummary").hidden = true;
    $("liveHelp").hidden = true;
    $("liveMessage").hidden = false;
    $("liveMessage").textContent = message;
}

function addReading(container, title, value) {
    const reading = document.createElement("div");
    const number = document.createElement("b");
    number.textContent = value;
    reading.append(title, number);
    container.append(reading);
}

function renderLive(data, faces) {
    const hasScores = faces.some(face => Number.isFinite(face.distance));
    $("liveSummary").hidden = false;
    $("liveCount").textContent = faces.length;
    $("liveTime").textContent = Math.round(data.client_latency_ms) + " ms";
    if (Number.isFinite(data.identification_threshold)) {
        $("liveLimit").textContent = formatDistance(data.identification_threshold);
    }
    $("limitCell").hidden = !hasScores || $("liveLimit").textContent === "—";
    $("liveHelp").hidden = !hasScores;
    $("liveMessage").hidden = faces.length !== 0;
    if (!faces.length) {
        $("liveMessage").textContent = "No faces detected in this frame.";
        return;
    }

    // Older servers omit gallery_size. An absent distance means there was no profile to compare.
    $("galleryHint").hidden = data.gallery_size != null ? data.gallery_size > 0 : hasScores;
    if (!hasScores) {
        const unknown = document.createElement("strong");
        unknown.className = "empty-match unknown";
        unknown.textContent = "Unknown";
        $("webcamResults").append(unknown);
        return;
    }

    // Keep cards in the same left-to-right order as faces in the unmirrored feed.
    const ordered = [...faces].sort((a, b) => a.box.x - b.box.x);
    ordered.forEach((face, index) => {
        const card = document.createElement("article");
        card.className = "live-match";
        const heading = document.createElement("h3");
        const name = document.createElement("span");
        name.className = face.name === "Unknown" ? "unknown" : "known";
        name.textContent = face.name;
        heading.append(name);
        if (ordered.length > 1) {
            const position = document.createElement("small");
            position.textContent = ordered.length === 2
                ? (index === 0 ? "Left" : "Right")
                : `Face ${index + 1} of ${ordered.length}`;
            heading.append(position);
        }
        card.append(heading);
        const readings = document.createElement("div");
        readings.className = "readings";
        if (Number.isFinite(face.distance)) {
            addReading(readings, "Distance", formatDistance(face.distance));
        }
        if (Number.isFinite(face.confidence)) {
            addReading(readings, "Est. confidence", formatConfidence(face.confidence));
            const bar = document.createElement("progress");
            bar.max = 1;
            bar.value = face.confidence;
            bar.setAttribute("aria-label", "Estimated match confidence");
            card.append(readings, bar);
        } else if (readings.childElementCount) {
            card.append(readings);
        }
        $("webcamResults").append(card);
    });
}

// Each camera or video run owns its peak. Stopping preserves the last result.
function beginScan(mode) {
    latestScan = { mode, peak: 0 };
    return latestScan;
}

function updateScanMetrics(scan, count, data) {
    if (scan !== latestScan) return;
    scan.peak = Math.max(scan.peak, count);
    if (scan.mode === "Live") $("livePeak").textContent = scan.peak;
    const single = scan.mode === "Image";
    $("faceMetricLabel").textContent = single ? "Faces detected" : `Peak faces · ${scan.mode}`;
    $("faceMetric").title = single ? "Faces detected in the last image"
        : "Most faces detected together in one frame of the last " + scan.mode.toLowerCase() + " session";
    $("totalFaces").textContent = scan.peak;

    const latency = data.latency_ms ?? data.client_latency_ms;
    if (latency != null) {
        $("responseTime").textContent = Math.round(latency) + " ms";
        $("responseTime").title = data.latency_ms != null
            ? "Backend-reported latency" : "Total API response time";
    }
}

function renderResults(data, target, scan) {
    const container = $(target);
    const faces = getFaces(data);

    container.replaceChildren();

    updateScanMetrics(scan, faces.length, data);

    if (target === "webcamResults") return renderLive(data, faces);
    if (!faces.length) {
        container.textContent = "No faces detected.";
        return;
    }

    faces.forEach(face => {
        const name = face.name || face.identity || "Unknown";
        const unknown = name.toLowerCase() === "unknown";

        const item = document.createElement("div");
        item.className = "result-item";

        const person = document.createElement("strong");
        person.className = unknown ? "unknown" : "known";
        person.textContent = name;

        const details = document.createElement("span");

        if (face.distance != null) {
            details.textContent =
                "Distance: " + Number(face.distance).toFixed(3);
        } else {
            details.textContent = unknown ? "Unknown" : "Matched";
        }

        item.append(person, details);
        container.appendChild(item);
    });
}

// ========================================
// Face Bounding Boxes
// ========================================

function drawBoxes(canvas, source, data) {
    const width = source.videoWidth || source.naturalWidth;
    const height = source.videoHeight || source.naturalHeight;

    if (!width || !height) return;

    canvas.width = width;
    canvas.height = height;

    const ctx = canvas.getContext("2d");

    ctx.clearRect(0, 0, width, height);

    const scaleX = width / (
        data.width || data.image_width || width
    );

    const scaleY = height / (
        data.height || data.image_height || height
    );

    getFaces(data).forEach(face => {
        const box = face.box || face.bbox;

        if (!box) return;

        const values = Array.isArray(box)
            ? box
            : [box.x, box.y, box.width, box.height];

        if (!values.every(Number.isFinite)) return;

        const x = values[0] * scaleX;
        const y = values[1] * scaleY;
        const w = values[2] * scaleX;
        const h = values[3] * scaleY;

        const name = face.name || face.identity || "Unknown";

        const color = name.toLowerCase() === "unknown"
            ? "#f59e0b"
            : "#22c55e";

        const fontSize = Math.max(16, width * 0.025);

        ctx.strokeStyle = color;
        ctx.lineWidth = Math.max(3, width * 0.004);
        ctx.strokeRect(x, y, w, h);

        if (canvas.id === "webcamCanvas") {
            ctx.font = `600 ${fontSize}px Arial`;
            const labelWidth = Math.min(width, ctx.measureText(name).width + 18);
            const labelHeight = fontSize + 12;
            const left = Math.min(x, width - labelWidth);
            const top = y >= labelHeight ? y - labelHeight : Math.min(height - labelHeight, y + h);
            ctx.fillStyle = "#061425ed";
            ctx.fillRect(left, top, labelWidth, labelHeight);
            ctx.fillStyle = color;
            ctx.fillText(name, left + 9, top + fontSize + 1, labelWidth - 18);
            return;
        }

        ctx.font = `bold ${fontSize}px Arial`;

        const labelWidth = ctx.measureText(name).width + 20;
        const labelY = Math.max(0, y - fontSize - 12);

        ctx.fillStyle = color;
        ctx.fillRect(x, labelY, labelWidth, fontSize + 12);

        ctx.fillStyle = "#ffffff";
        ctx.fillText(name, x + 10, labelY + fontSize + 2);
    });
}

function clearCanvas(id) {
    const canvas = $(id);

    canvas.getContext("2d").clearRect(
        0, 0, canvas.width, canvas.height
    );
}

// ========================================
// Image Recognition
// ========================================

$("browseImage").addEventListener("click", () => {
    $("imageInput").click();
});

function displayImage(file) {
    if (!file || !file.type.startsWith("image/")) {
        notify("Please select a valid image.", true);
        return;
    }

    selectedImage = file;

    if (imageURL) URL.revokeObjectURL(imageURL);

    imageURL = URL.createObjectURL(file);

    $("imagePreview").src = imageURL;
    showPreview("image", true);

    clearCanvas("imageCanvas");

    $("imageResults").textContent = "Ready for recognition.";
}

$("imageInput").addEventListener("change", event => {
    if (event.target.files[0]) {
        displayImage(event.target.files[0]);
    }
});

for (const [area, input] of [["imageDropzone","imageInput"], ["videoDropzone","videoInput"], ["enrollDropzone","personImage"]]) {
    const zone = $(area);
    zone.ondragover = event => {
        event.preventDefault();
        zone.classList.add("drag-over");
    };
    zone.ondragleave = () => zone.classList.remove("drag-over");
    zone.ondrop = event => {
        event.preventDefault();
        zone.classList.remove("drag-over");
        if (input === "personImage") {
            addPhotos(event.dataTransfer.files);
            return;
        }
        const file = event.dataTransfer.files[0];
        if (!file?.type.startsWith($(input).accept.split("*")[0])) {
            return notify("Choose a file of the requested type.", true);
        }
        const files = new DataTransfer();
        files.items.add(file);
        $(input).files = files.files;
        $(input).dispatchEvent(new Event("change"));
    };
}

$("recognizeImage").addEventListener("click", async () => {
    if (!selectedImage) {
        notify("Please upload an image first.", true);
        return;
    }

    const file = selectedImage;
    const scan = beginScan("Image");
    const button = $("recognizeImage");

    button.disabled = true;
    button.textContent = "Analyzing...";
    $("imageResults").textContent = "Processing image...";

    try {
        await $("imagePreview").decode();

        const data = await recognize(file);

        if (selectedImage !== file) return;

        renderResults(data, "imageResults", scan);
        drawBoxes($("imageCanvas"), $("imagePreview"), data);

        notify("Image analysis completed.");

    } catch (error) {
        notify(error.message, true);
        $("imageResults").textContent = error.message;

    } finally {
        button.disabled = false;
        button.textContent = "Analyze image";
    }
});

$("clearImage").addEventListener("click", () => {
    selectedImage = null;

    if (imageURL) URL.revokeObjectURL(imageURL);

    imageURL = null;

    $("imageInput").value = "";
    $("imagePreview").removeAttribute("src");
    showPreview("image", false);
    $("imageResults").textContent = "Analyze an image to see matches.";

    clearCanvas("imageCanvas");
});

// ========================================
// Frame Capture
// ========================================

async function captureFrame(video, filename = "frame.jpg") {
    if (video.readyState < 2 || !video.videoWidth) {
        throw new Error("Camera or video is not ready.");
    }

    const canvas = document.createElement("canvas");

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    canvas.getContext("2d").drawImage(
        video, 0, 0, canvas.width, canvas.height
    );

    return new Promise((resolve, reject) => {
        canvas.toBlob(blob => {
            if (!blob) {
                reject(new Error("Frame capture failed."));
                return;
            }

            resolve(new File([blob], filename, {
                type: "image/jpeg"
            }));
        }, "image/jpeg", 0.85);
    });
}

// ========================================
// Live Webcam Recognition
// ========================================

$("startCamera").addEventListener("click", async () => {
    if (cameraStream) return;

    const button = $("startCamera");
    button.disabled = true;

    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: {
                width: { ideal: 640 },
                height: { ideal: 480 }
            },
            audio: false
        });

        if (!$("webcam").classList.contains("active")) {
            stream.getTracks().forEach(track => track.stop());
            return;
        }

        cameraStream = stream;
        showPreview("webcam", true);
        resetLive("Waiting for the first frame…");
        stream.getVideoTracks()[0].onended = () => {
            if (cameraStream === stream) stopCamera();
        };

        $("webcamFeed").srcObject = stream;
        await $("webcamFeed").play();

        if (cameraStream !== stream) return;
        const scan = beginScan("Live");
        notify("Camera started.");

        cameraTimer = setInterval(async () => {
            if (cameraBusy || !cameraStream) return;

            cameraBusy = true;

            const currentStream = cameraStream;

            try {
                const frame = await captureFrame($("webcamFeed"));
                const data = await recognize(frame);

                if (currentStream !== cameraStream) return;

                renderResults(data, "webcamResults", scan);
                drawBoxes(
                    $("webcamCanvas"),
                    $("webcamFeed"),
                    data
                );

            } catch (error) {
                if (currentStream !== cameraStream) return;
                clearCanvas("webcamCanvas");
                resetLive(error.message);

            } finally {
                cameraBusy = false;
            }
        }, 1200);

    } catch (error) {
        stopCamera();
        notify(error.message, true);

    } finally {
        button.disabled = false;
    }
});

function stopCamera() {
    clearInterval(cameraTimer);
    cameraTimer = null;

    if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
        cameraStream = null;
    }

    showPreview("webcam", false);
    resetLive("Start the camera to see live matches.");
    $("webcamFeed").srcObject = null;

    clearCanvas("webcamCanvas");
}

$("stopCamera").addEventListener("click", () => {
    stopCamera();
    notify("Camera stopped.");
});

// ========================================
// Video Recognition
// ========================================

$("browseVideo").addEventListener("click", () => {
    $("videoInput").click();
});

$("videoInput").addEventListener("change", event => {
    const file = event.target.files[0];

    if (!file) return;

    stopVideo();

    if (videoURL) URL.revokeObjectURL(videoURL);

    videoURL = URL.createObjectURL(file);

    showPreview("video", true);
    $("videoPreview").src = videoURL;
    $("videoProgress").value = 0;
    $("videoResults").textContent = "Video ready for analysis.";

    clearCanvas("videoCanvas");
});

$("clearVideo").onclick = () => {
    stopVideo();
    $("videoPreview").removeAttribute("src");
    $("videoPreview").load();
    $("videoInput").value = "";
    $("videoProgress").hidden = true;
    $("videoResults").textContent = "Analyze a video to see matches.";
    URL.revokeObjectURL(videoURL);
    videoURL = null;
    showPreview("video", false);
};
$("videoPreview").onerror = () => {
    if (videoURL) notify("Unable to play this video. Try a different format.", true);
};

$("recognizeVideo").addEventListener("click", async () => {
    const video = $("videoPreview");

    if (!videoURL) {
        notify("Please upload a video first.", true);
        return;
    }

    if (videoTimer) {
        stopVideo();
        return;
    }

    try {
        if (video.ended) video.currentTime = 0;

        const currentSource = videoURL;
        await video.play();
        if (videoURL !== currentSource || !$("video").classList.contains("active") || videoTimer) return;

        const scan = beginScan("Video");
        $("videoProgress").hidden = false;
        $("recognizeVideo").textContent = "Stop analysis";

        videoTimer = setInterval(async () => {
            if (videoBusy || video.paused || video.ended) return;

            videoBusy = true;

            const currentTimer = videoTimer;

            try {
                const frame = await captureFrame(video);
                const data = await recognize(frame);

                if (videoTimer !== currentTimer) return;

                renderResults(data, "videoResults", scan);
                drawBoxes($("videoCanvas"), video, data);

                if (Number.isFinite(video.duration)) {
                    $("videoProgress").value =
                        (video.currentTime / video.duration) * 100;
                }

            } catch (error) {
                $("videoResults").textContent = error.message;

            } finally {
                videoBusy = false;
            }
        }, 1000);

    } catch (error) {
        notify(error.message, true);
    }
});

function stopVideo() {
    clearInterval(videoTimer);
    videoTimer = null;

    $("videoPreview").pause();
    $("recognizeVideo").textContent = "Analyze video";

    clearCanvas("videoCanvas");
}

$("videoPreview").addEventListener("ended", () => {
    stopVideo();

    $("videoProgress").value = 100;
    notify("Video playback completed.");
});

// ========================================
// Person Enrollment
// ========================================

function enrollmentName() {
    const field = $("personName");
    const name = field.value.trim();
    if (!name || name.toLowerCase() === "unknown") {
        field.focus();
        notify(name ? "Enter a name other than Unknown." : "Enter a full name first.", true);
        return "";
    }
    return name;
}

function stopBurst(error = "") {
    if (!activeBurst) return;
    activeBurst.stream?.getTracks().forEach(track => track.stop());
    activeBurst = null;
    $("burstPreview").srcObject = null;
    $("burstPanel").hidden = true;
    $("photoSources").hidden = false;
    $("burstError").textContent = error;
    updateSelection();
}

async function startBurst(retake = null) {
    if (activeBurst || savingPhotos || !enrollmentName()) return;
    if (!navigator.mediaDevices?.getUserMedia) {
        $("burstError").textContent = "Camera unavailable. Open this page on localhost or HTTPS, or upload photos.";
        return;
    }
    const session = { stream: null };
    activeBurst = session;
    const target = retake ? 1 : 10;
    const video = $("burstPreview");
    const status = $("burstStatus");
    const progress = $("burstProgress");
    const files = [];
    const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
    $("burstError").textContent = $("enrollmentResult").textContent = "";
    $("burstCountdown").textContent = "";
    status.textContent = "Opening camera…";
    progress.max = target;
    progress.value = 0;
    $("photoSources").hidden = true;
    $("burstPanel").hidden = false;
    updateSelection();
    $("cancelBurst").focus({preventScroll: true});
    $("burstPanel").scrollIntoView({block: "nearest"});
    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: "user", width: {ideal: 1280}, height: {ideal: 720} },
            audio: false
        });
        // Permission may arrive after Cancel, navigation, or a new capture.
        if (session !== activeBurst) {
            stream.getTracks().forEach(track => track.stop());
            return;
        }
        session.stream = stream;
        const track = stream.getVideoTracks()[0];
        track.onended = () => {
            if (session === activeBurst) stopBurst("Camera disconnected. Reconnect it and try again.");
        };
        video.srcObject = stream;
        await video.play();
        for (let seconds = 3; seconds > 0; seconds--) {
            if (session !== activeBurst) return;
            $("burstCountdown").textContent = seconds;
            status.textContent = retake ? "Retaking photo #" + retake.number : "Center your face in the frame";
            await wait(1000);
        }
        if (session !== activeBurst) return;
        $("burstCountdown").textContent = "";
        while (files.length < target) {
            if (session !== activeBurst) return;
            if (track.muted || track.readyState !== "live" || video.paused) {
                throw new Error("Camera paused. Check the camera and try again.");
            }
            const number = retake ? retake.number : nextPhotoNumber + files.length;
            const file = await captureFrame(video, "camera-" + number + ".jpg");
            if (session !== activeBurst) return;
            files.push(file);
            progress.value = files.length;
            status.textContent = files.length + " of " + target + " captured";
            if (files.length < target) await wait(600);
        }
    } catch (error) {
        if (session !== activeBurst) return;
        const messages = {
            NotAllowedError: "Allow camera access in your browser, then try again.",
            NotFoundError: "No camera found. Connect a camera or upload photos.",
            NotReadableError: "Camera unavailable. Close other apps using it and try again."
        };
        stopBurst(messages[error.name] || error.message || "Camera capture failed. Try again.");
        return;
    }
    stopBurst();
    if (retake) {
        replacePhoto(retake, files[0]);
    } else {
        addPhotos(files);
        $("selectionHeader").scrollIntoView({block: "center"});
    }
}

$("startBurst").onclick = () => startBurst();
$("cancelBurst").onclick = () => stopBurst();
document.addEventListener("visibilitychange", () => {
    if (document.hidden) stopBurst();
});

function updateSelection() {
    const busy = savingPhotos || !!activeBurst;
    const count = selection.length;
    const ready = selection.filter(item => item.status === "ready").length;
    const failed = selection.filter(item => item.status === "invalid");
    $("selectionHeader").hidden = !count;
    $("photoSources").classList.toggle("compact", count > 0);
    $("pickText").textContent = count ? "Add more photos" : "Choose photos or drop here";
    $("photoSummary").textContent = `${ready} of ${count} ready` +
        (failed.length ? " · Check " + failed.map(item => "#" + item.number).join(", ") : "");
    $("photoSummary").classList.toggle("has-errors", failed.length > 0);
    $("saveEnrollment").disabled = busy || !count || ready !== count;
    $("saveLabel").textContent = savingPhotos ? "Saving…" : "Enroll person";
    $("startBurst").disabled = $("personName").disabled = $("personImage").disabled = $("clearSelection").disabled = busy;
    for (const item of selection) {
        item.row.querySelectorAll("button, input").forEach(control => control.disabled = busy);
    }
}

function setPhotoState(item, status, message) {
    item.status = status;
    item.row.dataset.state = status;
    item.row.querySelector(".check-result").textContent = message;
}

// Use the same detector as recognition, without writing any samples during validation.
async function checkPhotos() {
    if (checkingPhotos) return;
    checkingPhotos = true;
    try {
        let item;
        while ((item = selection.find(entry => entry.status === "pending"))) {
            setPhotoState(item, "checking", "Checking for a face…");
            try {
                const count = getFaces(await recognize(item.file)).length;
                if (count === 1) setPhotoState(item, "ready", "One face detected");
                else setPhotoState(item, "invalid", count
                    ? `${count} faces detected. Choose a solo photo.`
                    : "No face detected. Replace this photo.");
            } catch (error) {
                setPhotoState(item, "invalid", error.message);
            }
            // Replaced or removed items own detached rows and cannot change the new selection.
            updateSelection();
        }
    } finally {
        checkingPhotos = false;
    }
}

function replacePhoto(item, file) {
    const index = selection.indexOf(item);
    if (savingPhotos || activeBurst || index < 0 || !file) return;
    const replacement = createPhoto(file, item.number);
    selection[index] = replacement;
    item.row.replaceWith(replacement.row);
    URL.revokeObjectURL(item.url);
    selectionChanged();
    replacement.row.scrollIntoView({block: "nearest"});
}

function createPhoto(file, number) {
    const row = $("enrollPhoto").content.firstElementChild.cloneNode(true);
    const item = { file, number, row, url: URL.createObjectURL(file) };
    const preview = row.querySelector("img");
    preview.onerror = () => { preview.hidden = true; };
    preview.src = item.url;
    row.querySelector("b").textContent = "Photo #" + number;
    const filename = row.querySelector(".filename");
    filename.textContent = filename.title = file.name;
    const replace = row.querySelector(".replace");
    const retake = row.querySelector(".retake");
    retake.title = "Retake photo " + number + " with camera";
    retake.setAttribute("aria-label", retake.title);
    retake.onclick = () => startBurst(item);
    const picker = row.querySelector("input");
    replace.setAttribute("aria-label", "Replace photo " + number);
    replace.onclick = () => picker.click();
    picker.onchange = () => replacePhoto(item, picker.files[0]);
    const remove = row.querySelector(".remove");
    remove.setAttribute("aria-label", "Remove photo " + number);
    remove.title = "Remove from selection";
    remove.onclick = () => {
        const index = selection.indexOf(item);
        if (savingPhotos || activeBurst || index < 0) return;
        selection.splice(index, 1);
        row.remove();
        URL.revokeObjectURL(item.url);
        selectionChanged();
    };
    if (file.size > 10 * 1024 * 1024) {
        setPhotoState(item, "invalid", "Photo exceeds 10 MB. Choose a smaller file.");
    } else if (file.type && !file.type.startsWith("image/")) {
        setPhotoState(item, "invalid", "Choose an image file.");
    } else {
        setPhotoState(item, "pending", "Waiting to check…");
    }
    return item;
}

function selectionChanged() {
    if (!selection.length) nextPhotoNumber = 1;
    $("burstError").textContent = "";
    $("enrollmentResult").textContent = "";
    updateSelection();
    checkPhotos();
}

function addPhotos(files) {
    if (savingPhotos || activeBurst || !files.length) return;
    for (const file of files) {
        const item = createPhoto(file, nextPhotoNumber++);
        selection.push(item);
        $("enrollmentPhotos").append(item.row);
    }
    selectionChanged();
}

function clearSelection() {
    selection.forEach(item => URL.revokeObjectURL(item.url));
    selection.length = 0;
    $("enrollmentPhotos").replaceChildren();
    selectionChanged();
}

$("clearSelection").onclick = clearSelection;
$("personImage").onchange = event => {
    addPhotos(event.target.files);
    event.target.value = "";
};

$("enrollmentForm").addEventListener("submit", async event => {
    event.preventDefault();
    if (savingPhotos || activeBurst || !selection.length || selection.some(item => item.status !== "ready")) return;
    const name = enrollmentName();
    if (!name) return;
    const count = selection.length;
    const batch = count > 1;
    const form = new FormData();
    form.append("name", name);
    selection.forEach(item => form.append(batch ? "files" : "file", item.file));
    savingPhotos = true;
    updateSelection();
    $("enrollmentResult").textContent = "";
    try {
        await request(batch ? "/enroll/batch" : "/enroll", {method: "POST", body: form});
        $("personName").value = "";
        $("searchPerson").value = "";
        clearSelection();
        const message = `${count} ${batch ? "photos" : "photo"} saved for ${name}.`;
        $("enrollmentResult").textContent = message;
        notify(message);
        await loadGallery().catch(() => notify("Photos saved. Refresh the gallery to see them.", true));
    } catch (error) {
        if (error.photoErrors) {
            for (const failure of error.photoErrors) {
                const item = selection[failure.number - 1];
                if (item) setPhotoState(item, "invalid", failure.message);
            }
            $("enrollmentResult").textContent = "Nothing saved. Replace or remove the flagged photos.";
        } else {
            $("enrollmentResult").textContent = error.message;
            notify(error.message, true);
        }
    } finally {
        savingPhotos = false;
        updateSelection();
    }
});

// ========================================
// Face Gallery
// ========================================

function normalizeGallery(data) {
    const people = data.people ??
        data.persons ??
        data.gallery ??
        data.identities ??
        data;

    if (Array.isArray(people)) {
        return people.map(person => {
            return typeof person === "string"
                ? { name: person }
                : person;
        });
    }

    if (people && typeof people === "object") {
        return Object.entries(people)
            .filter(([name]) => ![
                "count", "total", "status", "message"
            ].includes(name))
            .map(([name, value]) => ({
                name,
                samples: typeof value === "number"
                    ? value
                    : Array.isArray(value)
                    ? value.length
                    : value?.samples
            }));
    }

    return [];
}

async function loadGallery() {
    const data = await request("/gallery");
    updateGallery(normalizeGallery(data));
}

function updateGallery(people) {
    galleryData = people;
    $("galleryHint").hidden = galleryData.length > 0;
    $("totalPersons").textContent = galleryData.length;
    renderGallery();
    if ($("photoDialog").open) {
        const current = people.find(item => item.name === $("photoDialog").dataset.person);
        if (current) showPhotos(current);
        else $("photoDialog").close();
    }
}

function renderGallery() {
    const search = $("searchPerson").value.trim().toLowerCase();
    const grid = $("galleryGrid");

    grid.replaceChildren();

    const filtered = galleryData.filter(person => {
        return String(person.name || "")
            .toLowerCase()
            .includes(search);
    });

    $("galleryEmpty").hidden = galleryData.length > 0;
    if (!filtered.length) {
        if (galleryData.length) grid.textContent = "No matching names found.";
        return;
    }

    filtered.forEach(person => {
        const card = document.createElement("div");
        card.className = "person-card";

        const avatar = document.createElement("div");
        avatar.className = "person-photo";
        if (person.photos?.length) {
            const image = document.createElement("img");
            image.src = person.photos[0].url;
            image.alt = "Saved photo of " + person.name;
            image.loading = "lazy";
            avatar.append(image, deleteButton(person));
        } else {
            avatar.textContent = "No photo";
        }

        const name = document.createElement("h3");
        name.textContent = person.name || "Unnamed";

        const details = document.createElement("p");

        details.textContent = person.samples != null
            ? `${person.samples} ${person.samples === 1 ? "photo" : "photos"}`
            : "Registered Person";

        const photos = document.createElement("button");
        photos.className = "secondary photo-button";
        photos.textContent = "View saved photos";
        photos.disabled = !person.photos?.length;
        photos.addEventListener("click", () => showPhotos(person));
        card.append(avatar, name, details, photos);
        grid.appendChild(card);
    });
}

function showPhotos(person) {
    $("photoDialog").dataset.person = person.name;
    $("photoTitle").textContent = person.name + " · Saved photos";
    const list = $("photoList");
    list.replaceChildren();
    for (const photo of person.photos || []) {
        const figure = document.createElement("figure");
        const image = document.createElement("img");
        image.src = photo.url;
        image.alt = "Saved enrollment photo of " + person.name;
        const caption = document.createElement("figcaption");
        caption.textContent = new Date(photo.created_at.replace(" ", "T") + "Z").toLocaleString();
        figure.append(image, caption, deleteButton(person, photo));
        list.appendChild(figure);
    }
    if (!$("photoDialog").open) $("photoDialog").showModal();
}

let pendingDelete = null;

function deleteButton(person, photo = null) {
    const button = document.createElement("button");
    const all = photo === null;
    button.className = all ? "delete-person" : "delete-photo";
    button.title = (all ? "Delete all photos of " : "Delete photo of ") + person.name;
    button.setAttribute("aria-label", button.title);
    button.append($("confirmDelete").querySelector("svg").cloneNode(true));
    if (!all) button.append("Delete photo");
    button.onclick = () => {
        if (document.body.classList.contains("legacy-server")) {
            location.assign($("legacyServer").querySelector("a").href);
            return;
        }
        pendingDelete = {person, photo};
        const count = person.photos.length;
        $("deleteTitle").textContent = all ? "Delete all photos?" : "Delete this photo?";
        $("deleteAction").textContent = all ? "Delete all photos" : "Delete photo";
        $("deleteName").textContent = person.name;
        $("deletePreview").src = (photo ?? person.photos[0]).url;
        if (all) {
            $("deleteWarning").textContent =
                `This will permanently delete ${count === 1 ? "1 photo" : "all " + count + " photos"} and remove this person from the gallery and recognition. This cannot be undone.`;
        } else {
            $("deleteWarning").textContent = count === 1
                ? "This is the last photo. Deleting it also removes this person from recognition and the gallery. This cannot be undone."
                : "This photo and its recognition data will be permanently deleted. The other photos will stay in the gallery.";
        }
        $("deleteError").textContent = "";
        $("deleteDialog").showModal();
    };
    return button;
}

$("cancelDelete").onclick = () => $("deleteDialog").close();
$("deleteDialog").oncancel = event => {
    if ($("confirmDelete").disabled) event.preventDefault();
};
$("deleteDialog").onclose = () => {
    pendingDelete = null;
    $("deletePreview").removeAttribute("src");
};
$("confirmDelete").onclick = async () => {
    if (!pendingDelete || $("confirmDelete").disabled) return;
    const {person, photo} = pendingDelete;
    $("confirmDelete").disabled = $("cancelDelete").disabled = true;
    try {
        const result = photo
            ? await request(photo.url, {method: "DELETE"})
            : await request("/gallery/person", {
                method: "DELETE",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({name: person.name, photo_ids: person.photos.map(item => item.id)})
            });
        $("deleteDialog").close();
        // Remove the deleted reference immediately, even if the subsequent refresh fails.
        updateGallery(galleryData.flatMap(item => {
            if (item.name !== person.name) return [item];
            if (!photo) return [];
            const photos = item.photos.filter(saved => saved.id !== photo.id);
            return photos.length ? [{...item, photos, samples: photos.length}] : [];
        }));
        notify(!photo ? "All photos and profile deleted." :
            result.samples ? "Photo deleted." : "Last photo and profile deleted.");
        await loadGallery().catch(() => notify("Deleted. Refresh to sync the gallery.", true));
    } catch (error) {
        $("deleteError").textContent = error.message;
    } finally {
        $("confirmDelete").disabled = $("cancelDelete").disabled = false;
    }
};

$("photoDialog").onclose = () => $("photoList").replaceChildren();


$("searchPerson").addEventListener("input", renderGallery);

$("refreshGallery").addEventListener("click", async () => {
    try {
        await loadGallery();
        notify("Gallery refreshed.");

    } catch (error) {
        notify(error.message, true);
    }
});

// ========================================
// Startup
// ========================================

checkBackend();
showPage(location.hash.slice(1));

setInterval(checkBackend, 10000);

window.addEventListener("pagehide", event => {
    stopCamera();
    stopBurst();
    stopVideo();

    if (event.persisted) return;
    if (imageURL) URL.revokeObjectURL(imageURL);
    if (videoURL) URL.revokeObjectURL(videoURL);
    selection.forEach(item => URL.revokeObjectURL(item.url));
});
