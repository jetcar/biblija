(() => {
  const state = {
    books: [],
    currentChapter: null,
    currentComic: null,
    viewMode: "text",
    loadedAudioKey: null,
    usingSpeechFallback: false,
    fontSize: parseInt(localStorage.getItem("readerFontSize") || "19", 10),
    theme: localStorage.getItem("readerTheme") || "dark",
  };

  const tocEl = document.getElementById("toc");
  const searchInput = document.getElementById("searchInput");
  const searchResultsEl = document.getElementById("searchResults");
  const chapterContentEl = document.getElementById("chapterContent");
  const comicViewEl = document.getElementById("comicView");
  const animeViewEl = document.getElementById("animeView");
  const modeSwitchEl = document.getElementById("modeSwitch");
  const modeTextBtn = document.getElementById("modeTextBtn");
  const modeComicBtn = document.getElementById("modeComicBtn");
  const modeAnimeBtn = document.getElementById("modeAnimeBtn");
  const bookCrumbEl = document.getElementById("bookCrumb");
  const readingMetaEl = document.getElementById("readingMeta");
  const prevBtn = document.getElementById("prevChapterBtn");
  const nextBtn = document.getElementById("nextChapterBtn");
  const readerScrollEl = document.getElementById("readerScroll");

  const audioEl = document.getElementById("audioEl");
  const playPauseBtn = document.getElementById("playPauseBtn");
  const playIcon = document.getElementById("playIcon");
  const listenQuickBtn = document.getElementById("listenQuickBtn");
  const audioChapterName = document.getElementById("audioChapterName");
  const audioStatus = document.getElementById("audioStatus");
  const seekBar = document.getElementById("seekBar");
  const currentTimeLabel = document.getElementById("currentTimeLabel");
  const durationLabel = document.getElementById("durationLabel");
  const sectionSelect = document.getElementById("sectionSelect");
  const voiceSelect = document.getElementById("voiceSelect");
  const speedSelect = document.getElementById("speedSelect");
  const autoNextCheckbox = document.getElementById("autoNextCheckbox");
  const downloadAudioBtn = document.getElementById("downloadAudioBtn");

  const sidebar = document.getElementById("sidebar");
  const sidebarBackdrop = document.getElementById("sidebarBackdrop");
  const openSidebarBtn = document.getElementById("openSidebarBtn");
  const closeSidebarBtn = document.getElementById("closeSidebarBtn");
  const themeToggleBtn = document.getElementById("themeToggleBtn");
  const fontDownBtn = document.getElementById("fontDownBtn");
  const fontUpBtn = document.getElementById("fontUpBtn");

  function applyTheme(theme) {
    state.theme = theme;
    document.documentElement.setAttribute("data-theme", theme);
    themeToggleBtn.textContent = theme === "dark" ? "☀" : "☾";
    localStorage.setItem("readerTheme", theme);
  }

  function applyFontSize(size) {
    state.fontSize = Math.min(28, Math.max(14, size));
    document.documentElement.style.setProperty("--reader-size", `${state.fontSize}px`);
    localStorage.setItem("readerFontSize", String(state.fontSize));
  }

  function formatTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "00:00";
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }

  function currentAudioUrl() {
    if (!state.currentChapter) return "";
    const voice = voiceSelect.value;
    const section = sectionSelect.value;
    return `api/audio/${encodeURI(state.currentChapter.id)}?voice=${encodeURIComponent(voice)}&section=${encodeURIComponent(section)}`;
  }

  function currentAudioKey() {
    if (!state.currentChapter) return "";
    return `${state.currentChapter.id}|${voiceSelect.value}|${sectionSelect.value}`;
  }

  function hasPregeneratedAudio() {
    if (!state.currentChapter) return false;
    const list = state.currentChapter.available_audio || [];
    return list.some(
      (a) => a.voice === voiceSelect.value && a.section === sectionSelect.value
    );
  }

  function stopSpeechFallback() {
    if (state.usingSpeechFallback && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    state.usingSpeechFallback = false;
  }

  function resetAudioUI() {
    stopSpeechFallback();
    audioEl.pause();
    audioEl.removeAttribute("src");
    audioEl.load();
    state.loadedAudioKey = null;
    playIcon.textContent = "▶";
    playPauseBtn.classList.remove("loading");
    seekBar.value = 0;
    seekBar.disabled = true;
    currentTimeLabel.textContent = "00:00";
    durationLabel.textContent = "00:00";
    if (state.currentChapter) {
      downloadAudioBtn.href = currentAudioUrl();
      audioStatus.textContent = hasPregeneratedAudio()
        ? "MP3 готов · мгновенный старт"
        : "MP3 не сгенерирован (доступен голос браузера)";
    }
  }

  function startBrowserSpeechFallback() {
    if (!("speechSynthesis" in window) || !state.currentChapter) {
      audioStatus.textContent = "Озвучка недоступна";
      return;
    }
    const text =
      sectionSelect.value === "word"
        ? state.currentChapter.word_text
        : state.currentChapter.plain_text;
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = "ru-RU";
    utter.rate = parseFloat(speedSelect.value);
    utter.onstart = () => {
      state.usingSpeechFallback = true;
      playIcon.textContent = "❚❚";
      audioStatus.textContent = "Голос браузера (MP3 ещё не сгенерирован)";
    };
    utter.onend = () => {
      state.usingSpeechFallback = false;
      playIcon.textContent = "▶";
      audioStatus.textContent = "Озвучка завершена";
    };
    window.speechSynthesis.speak(utter);
  }

  async function togglePlay(forceStart = false) {
    if (!state.currentChapter) return;

    if (state.usingSpeechFallback && "speechSynthesis" in window) {
      if (!forceStart) {
        stopSpeechFallback();
        playIcon.textContent = "▶";
        audioStatus.textContent = "Остановлено";
        return;
      }
    }

    const key = currentAudioKey();
    if (state.loadedAudioKey === key && audioEl.src) {
      if (audioEl.paused) {
        await audioEl.play().catch(() => {});
      } else if (!forceStart) {
        audioEl.pause();
      }
      return;
    }

    stopSpeechFallback();
    const url = currentAudioUrl();
    downloadAudioBtn.href = url;

    // Fast check if MP3 exists on Rust server (streaming directly via HTTP Range!)
    try {
      const head = await fetch(url, { method: "HEAD" });
      if (!head.ok) {
        startBrowserSpeechFallback();
        return;
      }
      audioEl.src = url;
      audioEl.playbackRate = parseFloat(speedSelect.value);
      state.loadedAudioKey = key;
      await audioEl.play();
    } catch {
      startBrowserSpeechFallback();
    }
  }

  function renderToc() {
    tocEl.innerHTML = "";
    for (const book of state.books) {
      const group = document.createElement("div");
      group.className = "book-group";

      const title = document.createElement("div");
      title.className = "book-group-title";
      title.textContent = book.title;
      group.appendChild(title);

      for (const chap of book.chapters) {
        const btn = document.createElement("button");
        btn.className = "toc-item";
        btn.dataset.id = chap.id;
        const labelSpan = document.createElement("span");
        labelSpan.textContent = chap.title;
        btn.appendChild(labelSpan);
        const badgesWrap = document.createElement("span");
        badgesWrap.className = "toc-badges";
        if (chap.has_video) {
          const vBadge = document.createElement("span");
          vBadge.className = "anime-badge";
          vBadge.textContent = "▶ Аниме";
          badgesWrap.appendChild(vBadge);
        }
        if (chap.has_comic) {
          const badge = document.createElement("span");
          badge.className = "comic-badge";
          badge.textContent = "Комикс";
          badgesWrap.appendChild(badge);
        }
        if (badgesWrap.childNodes.length) {
          btn.appendChild(badgesWrap);
        }
        btn.addEventListener("click", () => {
          const nextMode =
            state.viewMode === "anime" && chap.has_video
              ? "anime"
              : state.viewMode === "comic" && chap.has_comic
                ? "comic"
                : "text";
          loadChapter(chap.id, false, nextMode);
          closeMobileSidebar();
        });
        group.appendChild(btn);
      }
      tocEl.appendChild(group);
    }
  }

  function highlightActiveToc(chapterId) {
    tocEl.querySelectorAll(".toc-item").forEach((el) => {
      el.classList.toggle("active", el.dataset.id === chapterId);
    });
  }

  function pauseAnimeVideo() {
    const vid = document.getElementById("animeVideo");
    if (vid && !vid.paused) {
      vid.pause();
    }
  }

  function setViewMode(mode) {
    const canAnime = Boolean(state.currentChapter?.has_video);
    const canComic = Boolean(state.currentChapter?.has_comic);
    let resolved = "text";
    if (mode === "anime" && canAnime) resolved = "anime";
    else if (mode === "comic" && canComic) resolved = "comic";

    if (resolved !== "anime") {
      pauseAnimeVideo();
    }

    state.viewMode = resolved;
    modeTextBtn.classList.toggle("active", resolved === "text");
    modeComicBtn.classList.toggle("active", resolved === "comic");
    modeAnimeBtn.classList.toggle("active", resolved === "anime");

    chapterContentEl.classList.toggle("hidden", resolved !== "text");
    comicViewEl.classList.toggle("hidden", resolved !== "comic");
    animeViewEl.classList.toggle("hidden", resolved !== "anime");

    if (resolved === "comic") {
      renderCurrentComic();
    } else if (resolved === "anime") {
      renderCurrentAnime();
    }
  }

  function renderCurrentAnime() {
    const chap = state.currentChapter;
    if (!chap?.has_video || !chap.video_url) return;
    const posterUrl = `api/comic-assets/${encodeURI(chap.id)}/panel-02.webp`;
    animeViewEl.innerHTML = `
      <div class="comic-header">
        <span class="comic-style-tag">Аниме · Пилотный выпуск</span>
        <h2>${chap.title}</h2>
        ${chap.epigraph ? `<p class="comic-epigraph">${chap.epigraph}</p>` : ""}
        <div class="comic-hint">Озвучка Silero v5 (Евгений) · Оригинальный эмбиент · Субтитры</div>
      </div>
      <div class="anime-player-frame">
        <video id="animeVideo" controls playsinline preload="metadata" poster="${posterUrl}">
          <source src="${chap.video_url}" type="video/mp4" />
          Ваш браузер не поддерживает воспроизведение MP4.
        </video>
      </div>
      <div class="anime-actions">
        <a class="pill-btn" href="${chap.video_url}" download="${chap.id.replace("/", "-")}-anime.mp4">⬇ Скачать MP4</a>
        <button class="nav-btn" id="animeToComicBtn">Открыть комикс</button>
        <button class="nav-btn" id="animeToTextBtn">Читать текст</button>
      </div>
    `;
    const vid = document.getElementById("animeVideo");
    if (vid) {
      vid.addEventListener("play", () => {
        stopSpeechFallback();
        if (!audioEl.paused) audioEl.pause();
      });
    }
    const toComic = document.getElementById("animeToComicBtn");
    if (toComic) toComic.addEventListener("click", () => switchModeAndUrl("comic"));
    const toText = document.getElementById("animeToTextBtn");
    if (toText) toText.addEventListener("click", () => switchModeAndUrl("text"));
  }

  function switchModeAndUrl(mode) {
    setViewMode(mode);
    if (state.currentChapter) {
      const q = state.viewMode === "text" ? "" : `?mode=${state.viewMode}`;
      history.replaceState(null, "", `${location.pathname}${q}#${state.currentChapter.id}`);
    }
  }

  async function renderCurrentComic() {
    if (!state.currentChapter?.has_comic) return;
    if (state.currentComic?.chapter_id !== state.currentChapter.id) {
      comicViewEl.innerHTML = `<p class="muted" style="text-align:center;">Загрузка комикса…</p>`;
      const resp = await fetch(`api/comics/${encodeURI(state.currentChapter.id)}`);
      if (!resp.ok) {
        comicViewEl.innerHTML = `<p class="muted" style="text-align:center;">Не удалось загрузить комикс.</p>`;
        return;
      }
      state.currentComic = await resp.json();
    }
    const comic = state.currentComic;
    const panelsHtml = (comic.panels || [])
      .map((p, idx) => {
        const captionHtml = p.caption
          ? `<p class="comic-caption">${p.caption}</p>`
          : "";
        const dialogueHtml = p.dialogue
          ? `<div class="comic-dialogue">
               ${p.speaker ? `<div class="comic-speaker">${p.speaker}</div>` : ""}
               <p class="comic-speech">«${p.dialogue}»</p>
             </div>`
          : "";
        return `
          <figure class="comic-panel">
            <div class="comic-panel-frame">
              <span class="comic-panel-num">КАДР ${idx + 1} / ${comic.panels.length}</span>
              <img src="${p.image_url}" alt="Кадр ${idx + 1}" loading="${idx < 2 ? "eager" : "lazy"}" />
            </div>
            <figcaption class="comic-panel-text">
              ${captionHtml}
              ${dialogueHtml}
            </figcaption>
          </figure>`;
      })
      .join("");

    comicViewEl.innerHTML = `
      <div class="comic-header">
        <span class="comic-style-tag">${comic.style || "Комикс"}</span>
        <h2>${comic.title || state.currentChapter.title}</h2>
        ${comic.epigraph ? `<p class="comic-epigraph">${comic.epigraph}</p>` : ""}
        <div class="comic-hint">Можно включить аудиоплеер внизу и слушать озвучку, листая кадры</div>
      </div>
      <div class="comic-strip">${panelsHtml}</div>
      <div class="comic-footer-cta">
        <button class="pill-btn" id="jumpToReasonBtn">Читать «Опору разума» и границу знания →</button>
      </div>
    `;
    const jumpBtn = document.getElementById("jumpToReasonBtn");
    if (jumpBtn) {
      jumpBtn.addEventListener("click", () => {
        setViewMode("text");
        const h3s = Array.from(chapterContentEl.querySelectorAll("h3"));
        const reasonHeading = h3s.find((el) => el.textContent.toLowerCase().includes("опора разума"));
        if (reasonHeading) {
          reasonHeading.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      });
    }
  }

  async function loadChapter(chapterId, autoPlay = false, preferMode = "text") {
    try {
      const resp = await fetch(`api/chapters/${encodeURI(chapterId)}`);
      if (!resp.ok) throw new Error("Глава не найдена");
      const chap = await resp.json();
      state.currentChapter = chap;
      state.currentComic = null;

      bookCrumbEl.textContent = `${chap.book_title} · ${chap.title}`;
      chapterContentEl.innerHTML = chap.html;
      readingMetaEl.textContent = `~${chap.reading_minutes} мин чтения · ${chap.word_count} слов`;
      prevBtn.disabled = !chap.prev_id;
      nextBtn.disabled = !chap.next_id;
      audioChapterName.textContent = chap.title;

      const hasAnyAlt = chap.has_comic || chap.has_video;
      modeSwitchEl.classList.toggle("hidden", !hasAnyAlt);
      modeComicBtn.classList.toggle("hidden", !chap.has_comic);
      modeAnimeBtn.classList.toggle("hidden", !chap.has_video);

      if (preferMode === "anime" && chap.has_video) {
        setViewMode("anime");
      } else if (preferMode === "comic" && chap.has_comic) {
        setViewMode("comic");
      } else {
        setViewMode("text");
      }

      highlightActiveToc(chap.id);
      readerScrollEl.scrollTo({ top: 0, behavior: "smooth" });
      const modeParam = state.viewMode === "text" ? "" : `?mode=${state.viewMode}`;
      history.replaceState(null, "", `${location.pathname}${modeParam}#${chap.id}`);

      resetAudioUI();
      if (autoPlay) {
        togglePlay(true);
      }
    } catch (err) {
      chapterContentEl.innerHTML = `<p>Ошибка загрузки главы: ${err.message}</p>`;
    }
  }

  let searchTimer = null;
  searchInput.addEventListener("input", () => {
    clearTimeout(searchTimer);
    const q = searchInput.value.trim();
    if (!q) {
      searchResultsEl.classList.add("hidden");
      tocEl.classList.remove("hidden");
      return;
    }
    searchTimer = setTimeout(async () => {
      const resp = await fetch(`api/search?q=${encodeURIComponent(q)}`);
      if (!resp.ok) return;
      const data = await resp.json();
      searchResultsEl.innerHTML = "";
      if (!data.results.length) {
        searchResultsEl.innerHTML = `<div class="book-group-title">Ничего не найдено</div>`;
      } else {
        for (const item of data.results) {
          const btn = document.createElement("button");
          btn.className = "search-item";
          btn.innerHTML = `
            <div class="search-item-book">${item.book_title}</div>
            <div>${item.title}</div>
            <div class="search-item-snippet">${item.snippet}</div>
          `;
          btn.addEventListener("click", () => {
            loadChapter(item.id);
            closeMobileSidebar();
          });
          searchResultsEl.appendChild(btn);
        }
      }
      tocEl.classList.add("hidden");
      searchResultsEl.classList.remove("hidden");
    }, 180);
  });

  audioEl.addEventListener("playing", () => {
    pauseAnimeVideo();
    playPauseBtn.classList.remove("loading");
    playIcon.textContent = "❚❚";
    audioStatus.textContent = "Воспроизведение (MP3 стрим)";
    seekBar.disabled = false;
  });

  audioEl.addEventListener("pause", () => {
    if (!audioEl.ended) {
      playIcon.textContent = "▶";
      audioStatus.textContent = "Пауза";
    }
  });

  audioEl.addEventListener("loadedmetadata", () => {
    durationLabel.textContent = formatTime(audioEl.duration);
    seekBar.max = audioEl.duration || 100;
    seekBar.disabled = false;
  });

  audioEl.addEventListener("timeupdate", () => {
    currentTimeLabel.textContent = formatTime(audioEl.currentTime);
    if (Number.isFinite(audioEl.duration) && audioEl.duration > 0) {
      seekBar.value = audioEl.currentTime;
    }
  });

  audioEl.addEventListener("ended", () => {
    playIcon.textContent = "▶";
    audioStatus.textContent = "Глава дочитана";
    if (autoNextCheckbox.checked && state.currentChapter?.next_id) {
      loadChapter(state.currentChapter.next_id, true);
    }
  });

  seekBar.addEventListener("input", () => {
    if (Number.isFinite(audioEl.duration)) {
      audioEl.currentTime = parseFloat(seekBar.value);
    }
  });

  playPauseBtn.addEventListener("click", () => togglePlay(false));
  listenQuickBtn.addEventListener("click", () => togglePlay(true));

  speedSelect.addEventListener("change", () => {
    audioEl.playbackRate = parseFloat(speedSelect.value);
  });

  voiceSelect.addEventListener("change", () => {
    const wasPlaying = !audioEl.paused;
    resetAudioUI();
    if (wasPlaying) togglePlay(true);
  });

  sectionSelect.addEventListener("change", () => {
    const wasPlaying = !audioEl.paused;
    resetAudioUI();
    if (wasPlaying) togglePlay(true);
  });

  prevBtn.addEventListener("click", () => {
    if (state.currentChapter?.prev_id) {
      loadChapter(state.currentChapter.prev_id, false, state.viewMode);
    }
  });
  nextBtn.addEventListener("click", () => {
    if (state.currentChapter?.next_id) {
      loadChapter(state.currentChapter.next_id, false, state.viewMode);
    }
  });

  modeTextBtn.addEventListener("click", () => switchModeAndUrl("text"));
  modeComicBtn.addEventListener("click", () => switchModeAndUrl("comic"));
  modeAnimeBtn.addEventListener("click", () => switchModeAndUrl("anime"));

  themeToggleBtn.addEventListener("click", () => {
    applyTheme(state.theme === "dark" ? "light" : "dark");
  });
  fontDownBtn.addEventListener("click", () => applyFontSize(state.fontSize - 2));
  fontUpBtn.addEventListener("click", () => applyFontSize(state.fontSize + 2));

  function openMobileSidebar() {
    sidebar.classList.add("open");
    sidebarBackdrop.classList.remove("hidden");
  }
  function closeMobileSidebar() {
    sidebar.classList.remove("open");
    sidebarBackdrop.classList.add("hidden");
  }
  openSidebarBtn.addEventListener("click", openMobileSidebar);
  closeSidebarBtn.addEventListener("click", closeMobileSidebar);
  sidebarBackdrop.addEventListener("click", closeMobileSidebar);

  async function init() {
    applyTheme(state.theme);
    applyFontSize(state.fontSize);

    const resp = await fetch("api/books");
    const data = await resp.json();
    state.books = data.books || [];
    renderToc();

    const params = new URLSearchParams(location.search);
    const modeParam = params.get("mode");
    const preferMode = modeParam === "anime" ? "anime" : modeParam === "comic" ? "comic" : "text";
    const hashId = decodeURIComponent(location.hash.replace(/^#/, ""));
    const firstId = state.books[0]?.chapters[0]?.id || "00-preface";
    await loadChapter(hashId || firstId, false, preferMode);
  }

  init();
})();
