'use strict';

const models = [
  ['Gemini-4-Argon',59.38,61.72,56.52,81.14,73.63,83.74,79.63,92.53,63.46,75.47,67.43,78.91],
  ['GPT-6.1-Sol',50.00,54.06,58.70,78.22,68.13,77.55,79.63,89.01,59.62,73.59,63.52,74.10],
  ['Claude-Opus-5.5',59.38,63.75,52.17,74.46,71.43,80.46,79.63,93.02,40.38,71.48,62.21,76.76],
  ['GPT-6-Astra',45.31,46.25,50.00,70.54,72.53,77.07,79.63,88.40,46.15,68.81,60.26,70.26],
  ['Claude-Sonnet-5.5',53.13,59.42,52.17,75.04,63.74,78.02,74.07,91.94,44.23,71.78,58.31,75.09],
  ['GPT-6-Sol',48.44,53.79,50.00,69.20,59.34,73.97,72.22,86.17,28.85,64.24,52.77,69.55],
  ['Qwen3.8-Max',45.31,47.86,45.65,69.17,61.54,72.58,70.37,86.31,34.62,58.86,52.77,67.01],
  ['Gemini-3.8-Flash',42.19,48.13,43.48,67.17,57.14,70.64,74.07,90.12,36.54,60.76,51.47,67.18],
  ['GPT-5.6-Sol',45.31,52.46,45.65,66.52,57.14,71.14,68.52,84.96,17.31,55.41,48.21,66.32],
  ['Kimi-K3',35.94,42.95,39.13,53.49,53.85,69.25,61.11,84.36,17.31,46.71,43.00,60.24],
  ['DeepSeek-V4.1-Flash',39.06,44.96,41.30,60.80,48.35,67.12,66.67,87.51,11.54,43.83,42.35,61.19],
  ['GPT-6-Luna',23.44,33.71,19.57,37.50,14.29,36.83,11.11,54.45,0.00,26.03,14.01,37.55]
];

let resultMetric = 'sr';
let resultColumn = 5;
let resultDescending = true;
const resultLabels = ['VSS','SARE','IGC','IRA','MST','overall'];
function renderResults(metric) {
  resultMetric = metric;
  const offset = metric === 'sr' ? 1 : 2;
  const indices = Array.from({length:6}, (_,i) => i*2+offset);
  const maxima = indices.map(index => Math.max(...models.map(model => model[index])));
  const sortIndex = indices[resultColumn];
  const sorted = [...models].sort((a,b) => (resultDescending ? b[sortIndex]-a[sortIndex] : a[sortIndex]-b[sortIndex]) || b[indices[5]]-a[indices[5]]);
  document.querySelector('#results-body').innerHTML = sorted.map((model,rank) => `<tr${model[sortIndex]===maxima[resultColumn]?' class="leading"':''}><th scope="row"><span class="rank">${String(rank+1).padStart(2,'0')}</span>${model[0]}</th>${indices.map((index,i) => `<td${model[index]===maxima[i]?' class="best"':''}>${model[index].toFixed(2)}</td>`).join('')}</tr>`).join('');
  document.querySelectorAll('[data-metric]').forEach(button => button.setAttribute('aria-pressed',String(button.dataset.metric===metric)));
  document.querySelector('#metric-note').textContent = `Sorted by ${resultLabels[resultColumn]} ${metric.toUpperCase()}, ${resultDescending ? 'descending' : 'ascending'}.`;
  document.querySelectorAll('[data-sort]').forEach(button => {
    const selected = Number(button.dataset.sort) === resultColumn;
    button.closest('th').setAttribute('aria-sort', selected ? (resultDescending ? 'descending' : 'ascending') : 'none');
    button.querySelector('.sort-indicator').textContent = selected ? (resultDescending ? '↓' : '↑') : '';
  });
}
document.querySelectorAll('[data-metric]').forEach(button => button.addEventListener('click',() => renderResults(button.dataset.metric)));
document.querySelectorAll('[data-sort]').forEach(button => button.addEventListener('click', () => {
  const column = Number(button.dataset.sort);
  resultDescending = column === resultColumn ? !resultDescending : true;
  resultColumn = column;
  renderResults(resultMetric);
}));
renderResults('sr');

const categories = {
  vss:{label:'Find the relevant evidence',name:'Visual Search & Selection',count:64,description:'Identify a target from its appearance, role, or surroundings, and compare candidates using the requested visual attributes.',types:[['NPC Search','Locate a person from descriptive clues and obtain the required information.'],['Comparative Selection','Inspect multiple candidates and select the one that satisfies the task criteria.']]},
  sare:{label:'Turn spatial instructions into actions',name:'Spatial Action & Route Execution',count:46,description:'Execute routes, visit required stations, and traverse doorways while satisfying the task’s spatial and ordering conditions.',types:[['Multi Stage Route','Follow an ordered itinerary of visits and interactions.'],['Constraint Route','Identify and register route stations from visual and spatial clues.'],['Door Traversal','Locate and cross the required doorway to reach a destination.']]},
  igc:{label:'Gather information and deliver it',name:'Information Gathering & Communication',count:91,description:'Acquire facts from the environment and NPCs, combine complementary information, and report it to the intended recipient.',types:[['Deliver Report','Inspect the requested facts and report them to the designated NPC.'],['Dialogue Handoff','Relay messages or simulated deliveries between people.'],['Distributed Information','Gather information from multiple NPCs and derive the required answer.']]},
  ira:{label:'Reason over changing instructions',name:'Instruction Reasoning & Adaptation',count:54,description:'Choose actions using conditional rules and revise the plan as new instructions arrive during the episode.',types:[['Conditional Instruction','Use observed facts and task rules to select the correct branch.'],['Instruction Revision','Incorporate updated instructions while retaining requirements that remain valid.']]},
  mst:{label:'Keep earlier observations useful',name:'Memory & State Tracking',count:52,description:'Maintain the relationship between objects, attributes, and places across intervening actions and observations.',types:[['State Tracking','Track object locations and attributes as the task progresses.'],['Spatial Memory Return','Return to a remembered location after completing intervening activities.']]}
};
const categoryTabs = [...document.querySelectorAll('[data-category]')];
function selectCategory(button) {
  const key = button.dataset.category;
  const item = categories[key];
  categoryTabs.forEach(tab => {tab.setAttribute('aria-selected',String(tab===button));tab.tabIndex=tab===button?0:-1;});
  const panel=document.querySelector('#category-panel');
  panel.setAttribute('aria-labelledby',button.id);
  panel.innerHTML=`<span class="detail-label">${item.label}</span><h3>${item.name}</h3><p>${item.description}</p><div class="task-types">${item.types.map(type=>`<article><h4>${type[0]}</h4><p>${type[1]}</p></article>`).join('')}</div><div class="category-total"><strong>${item.count}</strong><span>tasks in this category</span></div>`;
}
categoryTabs.forEach((button,index) => {
  button.addEventListener('click',()=>selectCategory(button));
  button.addEventListener('keydown',event=>{
    let next;
    if(event.key==='ArrowDown'||event.key==='ArrowRight') next=(index+1)%categoryTabs.length;
    if(event.key==='ArrowUp'||event.key==='ArrowLeft') next=(index-1+categoryTabs.length)%categoryTabs.length;
    if(event.key==='Home') next=0;
    if(event.key==='End') next=categoryTabs.length-1;
    if(next!==undefined){event.preventDefault();categoryTabs[next].focus();selectCategory(categoryTabs[next]);}
  });
});

const dialog=document.querySelector('#figure-dialog');
document.querySelectorAll('[data-zoom]').forEach(button=>button.addEventListener('click',()=>{
  const image=document.querySelector('#dialog-image');
  image.src=button.dataset.zoom;
  image.alt=button.querySelector('img').alt;
  dialog.showModal();
}));
document.querySelector('.dialog-close').addEventListener('click',()=>dialog.close());
dialog.addEventListener('click',event=>{if(event.target===dialog){const rect=dialog.getBoundingClientRect();if(event.clientX<rect.left||event.clientX>rect.right||event.clientY<rect.top||event.clientY>rect.bottom)dialog.close();}});

document.querySelector('#copy-citation').addEventListener('click',async()=>{
  const text=document.querySelector('#bibtex').textContent;
  const button=document.querySelector('#copy-citation');
  const status=document.querySelector('#copy-status');
  try{
    await navigator.clipboard.writeText(text);
    button.textContent='Copied';status.textContent='Citation copied to clipboard.';
    window.setTimeout(()=>{button.textContent='Copy citation';},2200);
  }catch{
    const range=document.createRange();range.selectNodeContents(document.querySelector('#bibtex'));
    const selection=window.getSelection();selection.removeAllRanges();selection.addRange(range);
    button.textContent='Select & copy';status.textContent='Citation selected. Use your keyboard copy shortcut.';
  }
});

const demoGrid = document.querySelector('#demo-grid');
const demoHotspots = document.querySelector('#demo-hotspots');
const wallVideo = document.querySelector('#demo-wall-video');
const speedControl = document.querySelector('#demo-speed');
let wallVisible = false;
const demoDialog = document.querySelector('#demo-dialog');
const demoPlayer = document.querySelector('#demo-player');
const previewToggle = document.querySelector('#demo-preview-toggle');
let previewsPlaying = !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
let selectedDemo = null;
let lastDemoStep = -1;
const visiblePreviews = new Set();
const overviewVideo = document.querySelector('#overview-video');

document.querySelector('#watch-overview').addEventListener('click', () => {
  overviewVideo.muted = false;
  overviewVideo.currentTime = 0;
  overviewVideo.play().catch(() => {});
});
overviewVideo.addEventListener('play', syncPreviews);
overviewVideo.addEventListener('pause', syncPreviews);
overviewVideo.addEventListener('ended', syncPreviews);

function syncPreviews() {
  previewToggle.setAttribute('aria-pressed', String(previewsPlaying));
  previewToggle.innerHTML = previewsPlaying ? 'Pause wall <span aria-hidden="true">Ⅱ</span>' : 'Play wall <span aria-hidden="true">▶</span>';
  const canPreview = previewsPlaying && overviewVideo.paused && !document.hidden && !demoDialog.open;
  const wallShouldPlay = canPreview && wallVisible;
  if (wallShouldPlay) {
    if (!wallVideo.getAttribute('src')) wallVideo.src = 'assets/demos/wall-5cols-6rows.mp4';
    wallVideo.playbackRate = Number(speedControl.value);
    wallVideo.play().catch(() => {});
  } else wallVideo.pause();
  demoGrid.querySelectorAll('video').forEach(video => {
    const shouldPlay = canPreview && visiblePreviews.has(video);
    if (shouldPlay) {
      if (!video.getAttribute('src')) video.src = video.dataset.src;
      video.playbackRate = Number(speedControl.value);
      video.play().catch(() => {});
    } else video.pause();
  });
}

const previewObserver = new IntersectionObserver(entries => {
  entries.forEach(entry => {
    if (entry.isIntersecting) visiblePreviews.add(entry.target);
    else visiblePreviews.delete(entry.target);
  });
  syncPreviews();
}, {threshold:0.15});
new IntersectionObserver(entries => {wallVisible = entries[0].isIntersecting;syncPreviews();}, {threshold:0.15}).observe(wallVideo);
speedControl.addEventListener('change', syncPreviews);
previewToggle.addEventListener('click', () => {previewsPlaying = !previewsPlaying;syncPreviews();});
document.addEventListener('visibilitychange', syncPreviews);

function showDemo(demo) {
  overviewVideo.pause();
  selectedDemo = demo;
  lastDemoStep = -1;
  document.querySelector('#demo-dialog-title').textContent = demo.title;
  document.querySelector('#demo-dialog-meta').textContent = `${demo.scene} · Task ${demo.id} · ${demo.rounds} rounds`;
  document.querySelector('#demo-goal').textContent = demo.summary;
  const download = document.querySelector('#demo-download');
  download.href = demo.video;
  download.setAttribute('download', demo.video.split('/').pop());
  demoPlayer.poster = demo.poster;
  demoPlayer.src = demo.video;
  demoPlayer.querySelectorAll('track').forEach(track => track.remove());
  const captions = document.createElement('track');
  captions.kind = 'captions';captions.label = 'Action captions';captions.srclang = 'en';captions.src = demo.captions;
  demoPlayer.append(captions);
  demoDialog.showModal();
  updateDemoAction();
  syncPreviews();
  demoPlayer.play().catch(() => {});
}
function updateDemoAction() {
  if (!selectedDemo) return;
  const action = selectedDemo.segments.find(segment => demoPlayer.currentTime >= segment.start && demoPlayer.currentTime < segment.end) || selectedDemo.segments.at(-1);
  if (!action || action.step === lastDemoStep) return;
  lastDemoStep = action.step;
  document.querySelector('#demo-round').textContent = `Round ${action.step + 1} / ${selectedDemo.rounds}`;
  document.querySelector('#demo-action').textContent = action.label;
  document.querySelector('#demo-action-speed').textContent = action.speed >= 1.05 ? `${action.speed.toFixed(1)}×` : '';
  const status = document.querySelector('#demo-action-status');
  status.dataset.failed = String(action.tool_success === false);
  status.textContent = action.tool_success === false ? 'Action unsuccessful' : action.tool === 'go_to' ? 'Teleport' : action.tool === 'finish_task' ? 'Task submitted' : '';
}
demoPlayer.addEventListener('timeupdate', updateDemoAction);
demoPlayer.addEventListener('seeked', updateDemoAction);
document.querySelector('#demo-close').addEventListener('click', () => demoDialog.close());
demoDialog.addEventListener('close', () => {
  demoPlayer.pause();demoPlayer.removeAttribute('src');demoPlayer.load();selectedDemo = null;syncPreviews();
});
demoDialog.addEventListener('click', event => {
  if (event.target !== demoDialog) return;
  const rect = demoDialog.getBoundingClientRect();
  if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) demoDialog.close();
});

fetch('assets/demos/demos.json').then(response => {
  if (!response.ok) throw new Error('Demo manifest unavailable');
  return response.json();
}).then(demos => {
  demos.forEach(demo => {
    const hotspot = document.createElement('button');hotspot.type = 'button';hotspot.className = 'demo-hotspot';
    hotspot.setAttribute('aria-label', `Play task ${demo.id}: ${demo.title}, ${demo.scene}, in 2K`);
    hotspot.title = `${demo.scene} · ${demo.title}`;
    const hotspotId = document.createElement('span');hotspotId.className = 'hotspot-id';hotspotId.textContent = demo.id;
    const hotspotScene = document.createElement('span');hotspotScene.className = 'hotspot-scene';hotspotScene.textContent = demo.scene;
    const hotspotPlay = document.createElement('span');hotspotPlay.className = 'hotspot-play';hotspotPlay.textContent = '▶';hotspotPlay.setAttribute('aria-hidden','true');
    hotspot.append(hotspotId,hotspotScene,hotspotPlay);hotspot.addEventListener('click', () => showDemo(demo));demoHotspots.append(hotspot);
    const card = document.createElement('article');card.className = 'demo-card';
    const button = document.createElement('button');button.className = 'demo-open';button.type = 'button';
    button.setAttribute('aria-label', `Play ${demo.title}, ${demo.scene}, in 2K`);
    const video = document.createElement('video');
    video.muted = true;video.loop = true;video.playsInline = true;video.preload = 'none';
    video.poster = demo.poster;video.dataset.src = demo.preview;video.setAttribute('aria-hidden', 'true');
    button.append(video);
    const play = document.createElement('span');play.className = 'demo-play';play.setAttribute('aria-hidden', 'true');
    play.innerHTML = '<svg viewBox="0 0 20 20"><path d="M5 2.5 17 10 5 17.5Z"/></svg>';
    const scene = document.createElement('span');scene.className = 'demo-scene';scene.textContent = demo.scene;
    const duration = document.createElement('span');duration.className = 'demo-duration';duration.textContent = `${Math.floor(demo.duration / 60)}:${String(Math.round(demo.duration % 60)).padStart(2,'0')} · 2K`;
    button.append(play, scene, duration);button.addEventListener('click', () => showDemo(demo));
    const copy = document.createElement('div');copy.className = 'demo-card-copy';
    const meta = document.createElement('p');
    const id = document.createElement('span');id.textContent = `Task ${demo.id}`;
    const rounds = document.createElement('span');rounds.textContent = `${demo.rounds} rounds · Completed`;
    meta.append(id, rounds);
    const title = document.createElement('h3');title.textContent = demo.title;
    const type = document.createElement('p');type.className = 'demo-type';type.textContent = demo.family;
    copy.append(meta, title, type);card.append(button, copy);demoGrid.append(card);previewObserver.observe(video);
  });
  syncPreviews();
}).catch(() => {
  demoGrid.innerHTML = '<p>The demo videos could not be loaded. Please reload the page.</p>';
  previewToggle.hidden = true;
});
