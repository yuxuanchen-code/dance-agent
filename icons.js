const icons={
 upload:'<path d="M12 16V3m-5 5 5-5 5 5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/>',
 reset:'<path d="M3 4v6h6M4 9a9 9 0 1 1 0 6" />',
 eye:'<path d="M2 12S6 5 12 5s10 7 10 7-4 7-10 7S2 12 2 12Z"/><circle cx="12" cy="12" r="3"/>',
 compare:'<rect x="3" y="4" width="18" height="16" rx="3"/><path d="M12 4v16"/>',
 chart:'<path d="M4 19V9m8 10V4m8 15v-6" stroke-width="2.3"/>',
 camera:'<path d="M3 7h4l2-3h6l2 3h4a1 1 0 0 1 1 1v10a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V8Z"/><circle cx="12" cy="13" r="4"/>',
 profile:'<circle cx="12" cy="8" r="4"/><path d="M4 21v-1a7 7 0 0 1 7-7h2a7 7 0 0 1 7 7v1"/>',
 tick:'<path d="m4 12 5 5L20 6"/>',
 orbit:'<path d="M8 6C4.5 6.8 2 9.2 2 12c0 3.5 4.5 6.5 10 6.5S22 15.5 22 12c0-2.8-2.5-5.2-6-6M5 3l3 3-2 4"/><path d="M12 8v8"/>',

 play:'<path fill="currentColor" d="M7 4.7 20 12 7 19.3Z"/>',
 pause:'<path stroke-width="4" d="M8 5v14M16 5v14"/>',
 left:'<path d="m14 5-7 7 7 7"/>',right:'<path d="m10 5 7 7-7 7"/>',
 close:'<path d="m6 6 12 12m0-12L6 18"/>',
 download:'<path d="M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5"/>',
 help:'<circle cx="12" cy="12" r="9"/><path d="M9 9a3 3 0 1 1 4.3 2.7c-1.2.6-1.3 1-1.3 2.3m0 2.8v.1"/>',
 sound:'<path d="M4 9h4l5-4v14l-5-4H4zM16 9q3 3 0 6m3-9q5 6 0 12"/>',
 muted:'<path d="M3 9h4l5-4v14l-5-4H3zm13 1 5 5m0-5-5 5"/>',
 expand:'<path d="M4 10V4h6m4 0h6v6m0 4v6h-6m-4 0H4v-6"/>',
 shrink:'<path d="M4 9h5V4m6 0v5h5m0 6h-5v5m-6 0v-5H4"/>',
 star:'<path d="m12 3 2.9 5.9 6.5.9-4.7 4.6 1.1 6.5-5.8-3-5.8 3 1.1-6.5L2.6 9.8l6.5-.9Z"/>',
 cube:'<path d="m12 2 9 5v10l-9 5-9-5V7Zm0 20V12m9-5-9 5-9-5"/>',
 film:'<rect x="3" y="4" width="18" height="16" rx="3"/><path d="m10 9 5 3-5 3Z"/>',
 spark:'<path d="M10 4Q10 13 2 13q8 0 8 9 0-9 8-9-8 0-8-9Zm8-3v7m-3.5-3.5h7"/>',
 replay:'<path d="M4 5v6h6"/><path d="M4.5 11a8 8 0 1 1 1.4 6"/>',
 soundwave:'<path stroke-width="2.6" d="M4 10v4m5-9v14m6-12v10m5-8v6"/>'
};
function icon(name,n=17){return '<svg width="'+n+'" height="'+n+'" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.85" aria-hidden="true">'+icons[name]+'</svg>'}
document.querySelectorAll('[data-icon]').forEach(e=>e.innerHTML=icon(e.dataset.icon,Number(e.dataset.size)||17));
