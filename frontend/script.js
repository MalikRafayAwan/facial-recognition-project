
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
let previewURL = null;
let toastTimer;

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

function showPage(page) {
    if (page !== "webcam") stopCamera();
    if (page !== "video") stopVideo();

    document.querySelectorAll(".page").forEach(section => {
        section.classList.remove("active");
    });

    document.querySelectorAll(".nav-link").forEach(button => {
        button.classList.toggle(
            "active",
            button.dataset.page === page
        );
    });

    $(page).classList.add("active");
    $("pageTitle").textContent = pageTitles[page];

    if (page === "gallery" || page === "dashboard") {
        loadGallery().catch(() => {});
    }
}

document.querySelectorAll("[data-page]").forEach(button => {
    button.addEventListener("click", () => {
        showPage(button.dataset.page);
    });
});

document.querySelectorAll("[data-target]").forEach(button => {
    button.addEventListener("click", () => {
        showPage(button.dataset.target);
    });
});

// ========================================
// Dark / Light Theme
// ========================================

if (localStorage.getItem("theme") === "light") {
    document.body.classList.add("light-mode");
}

function updateThemeIcon() {
    const light = document.body.classList.contains("light-mode");

    $("themeToggle").innerHTML = light
        ? '<i class="fa-solid fa-moon"></i>'
        : '<i class="fa-solid fa-sun"></i>';
}

updateThemeIcon();

$("themeToggle").addEventListener("click", () => {
    const light = document.body.classList.toggle("light-mode");

    localStorage.setItem("theme", light ? "light" : "dark");
    updateThemeIcon();
});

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

        throw new Error(message);
    }

    return data;
}

async function checkBackend() {
    try {
        const data = await request("/health");

        $("serverStatus").textContent = "Backend Online";
        $("statusDot").className = "status-dot online";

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
        $("serverStatus").textContent = "Backend Offline";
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

function renderResults(data, target) {
    const container = $(target);
    const faces = getFaces(data);

    container.replaceChildren();

    $("totalFaces").textContent = faces.length;

    const latency = data.latency_ms ?? data.client_latency_ms;

    if (latency != null) {
        $("responseTime").textContent =
            Math.round(latency) + " ms";

        $("responseTime").title = data.latency_ms != null
            ? "Backend-reported latency"
            : "Total API response time";
    }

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
    $("imageDropzone").hidden = true;
    $("imageContainer").hidden = false;

    clearCanvas("imageCanvas");

    $("imageResults").textContent = "Ready for recognition.";
}

$("imageInput").addEventListener("change", event => {
    if (event.target.files[0]) {
        displayImage(event.target.files[0]);
    }
});

const dropzone = $("imageDropzone");

dropzone.addEventListener("dragover", event => {
    event.preventDefault();
    dropzone.classList.add("drag-over");
});

dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("drag-over");
});

dropzone.addEventListener("drop", event => {
    event.preventDefault();

    dropzone.classList.remove("drag-over");
    displayImage(event.dataTransfer.files[0]);
});

$("recognizeImage").addEventListener("click", async () => {
    if (!selectedImage) {
        notify("Please upload an image first.", true);
        return;
    }

    const file = selectedImage;
    const button = $("recognizeImage");

    button.disabled = true;
    button.textContent = "Analyzing...";
    $("imageResults").textContent = "Processing image...";

    try {
        await $("imagePreview").decode();

        const data = await recognize(file);

        if (selectedImage !== file) return;

        renderResults(data, "imageResults");
        drawBoxes($("imageCanvas"), $("imagePreview"), data);

        notify("Image analysis completed.");

    } catch (error) {
        notify(error.message, true);
        $("imageResults").textContent = error.message;

    } finally {
        button.disabled = false;
        button.textContent = "Analyze Image";
    }
});

$("clearImage").addEventListener("click", () => {
    selectedImage = null;

    if (imageURL) URL.revokeObjectURL(imageURL);

    imageURL = null;

    $("imageInput").value = "";
    $("imagePreview").removeAttribute("src");
    $("imageContainer").hidden = true;
    $("imageDropzone").hidden = false;
    $("imageResults").textContent = "Upload an image.";

    clearCanvas("imageCanvas");
});

// ========================================
// Frame Capture
// ========================================

async function captureFrame(video) {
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

            resolve(new File([blob], "frame.jpg", {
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

        $("webcamFeed").srcObject = stream;
        await $("webcamFeed").play();

        notify("Camera started.");

        cameraTimer = setInterval(async () => {
            if (cameraBusy || !cameraStream) return;

            cameraBusy = true;

            const currentStream = cameraStream;

            try {
                const frame = await captureFrame($("webcamFeed"));
                const data = await recognize(frame);

                if (currentStream !== cameraStream) return;

                renderResults(data, "webcamResults");
                drawBoxes(
                    $("webcamCanvas"),
                    $("webcamFeed"),
                    data
                );

            } catch (error) {
                $("webcamResults").textContent = error.message;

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

    $("videoPreview").src = videoURL;
    $("videoProgress").value = 0;
    $("videoResults").textContent = "Video ready for analysis.";

    clearCanvas("videoCanvas");
});

$("recognizeVideo").addEventListener("click", async () => {
    const video = $("videoPreview");

    if (!videoURL) {
        notify("Please upload a video first.", true);
        return;
    }

    stopVideo();

    try {
        if (video.ended) video.currentTime = 0;

        await video.play();

        $("videoProgress").hidden = false;
        $("recognizeVideo").textContent = "Analyzing...";

        videoTimer = setInterval(async () => {
            if (videoBusy || video.paused || video.ended) return;

            videoBusy = true;

            const currentTimer = videoTimer;

            try {
                const frame = await captureFrame(video);
                const data = await recognize(frame);

                if (videoTimer !== currentTimer) return;

                renderResults(data, "videoResults");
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
    $("recognizeVideo").textContent = "Analyze Video";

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

$("personImage").addEventListener("change", event => {
    const file = event.target.files[0];

    if (!file) return;

    if (previewURL) URL.revokeObjectURL(previewURL);

    previewURL = URL.createObjectURL(file);

    $("enrollmentPreview").src = previewURL;
    $("enrollmentPreview").hidden = false;
});

$("enrollmentForm").addEventListener("submit", async event => {
    event.preventDefault();

    const name = $("personName").value.trim();
    const file = $("personImage").files[0];

    if (!name || !file) {
        notify("Enter a name and select a face image.", true);
        return;
    }

    const button = event.target.querySelector("button[type='submit']");
    button.disabled = true;

    const formData = new FormData();

    formData.append("name", name);
    formData.append("file", file);

    $("enrollmentResult").textContent = "Enrolling person...";

    try {
        await request("/enroll", {
            method: "POST",
            body: formData
        });

        $("enrollmentResult").textContent =
            name + " enrolled successfully.";

        notify("Person enrolled successfully.");

        event.target.reset();
        $("enrollmentPreview").hidden = true;

        if (previewURL) URL.revokeObjectURL(previewURL);
        previewURL = null;

        await loadGallery();

    } catch (error) {
        $("enrollmentResult").textContent = error.message;
        notify(error.message, true);

    } finally {
        button.disabled = false;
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

    galleryData = normalizeGallery(data);

    $("totalPersons").textContent =
        data.count ?? data.total_persons ?? galleryData.length;

    renderGallery();
}

function renderGallery() {
    const search = $("searchPerson").value.toLowerCase();
    const grid = $("galleryGrid");

    grid.replaceChildren();

    const filtered = galleryData.filter(person => {
        return String(person.name || "")
            .toLowerCase()
            .includes(search);
    });

    if (!filtered.length) {
        grid.textContent = "No enrolled persons found.";
        return;
    }

    filtered.forEach(person => {
        const card = document.createElement("div");
        card.className = "person-card";

        const avatar = document.createElement("div");
        avatar.className = "person-avatar";
        avatar.innerHTML = '<i class="fa-solid fa-user"></i>';

        const name = document.createElement("h3");
        name.textContent = person.name || "Unnamed";

        const details = document.createElement("p");

        details.textContent = person.samples != null
            ? `${person.samples} sample(s)`
            : "Registered Person";

        card.append(avatar, name, details);
        grid.appendChild(card);
    });
}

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
loadGallery().catch(() => {});

setInterval(checkBackend, 10000);

window.addEventListener("pagehide", () => {
    stopCamera();
    stopVideo();

    if (imageURL) URL.revokeObjectURL(imageURL);
    if (videoURL) URL.revokeObjectURL(videoURL);
    if (previewURL) URL.revokeObjectURL(previewURL);
});
