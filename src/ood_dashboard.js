() => {
  const host = () => document.querySelector('.gradio-container');

  const updateThemeUI = (isDark) => {
    document.documentElement.classList.toggle('dark', isDark);
    document.body.classList.toggle('dark', isDark);
    const container = host();
    if (container) {
      container.classList.toggle('dark', isDark);
    }
    const btn = document.querySelector('#theme-toggle');
    if (btn) {
      btn.innerHTML = isDark
        ? '<span class="theme-icon" title="Chuyển sang giao diện sáng">☀️</span>'
        : '<span class="theme-icon" title="Chuyển sang giao diện tối">🌙</span>';
      btn.setAttribute('aria-label', isDark ? 'Chuyển sang giao diện sáng' : 'Chuyển sang giao diện tối');
    }
    localStorage.setItem('urban-sound-theme', isDark ? 'dark' : 'light');
  };

  window.urbanToggleTheme = () => {
    const isCurrentlyDark = document.documentElement.classList.contains('dark') ||
                            document.body.classList.contains('dark') ||
                            localStorage.getItem('urban-sound-theme') === 'dark';
    updateThemeUI(!isCurrentlyDark);
  };

  const initialDark = localStorage.getItem('urban-sound-theme') === 'dark';
  updateThemeUI(initialDark);
  const analysisButton=document.querySelector('#analysis-toggle');
  if(analysisButton){analysisButton.title='Biểu đồ phân tích';analysisButton.setAttribute('aria-label','Biểu đồ phân tích');}
  window.urbanKeyboardController?.abort();
  const keyboardController=new AbortController();
  window.urbanKeyboardController=keyboardController;
  const clickButton=(selector)=>{
    const node=document.querySelector(selector);
    if(node&&!node.disabled&&node.getAttribute('aria-disabled')!=='true')node.click();
  };
  const accordionHeader=(id)=>document.querySelector(`#${id}`)?.querySelector(':scope > button, :scope > summary, button[aria-expanded]');
  const toggleAccordion=(id)=>{
    const root=document.getElementById(id);if(!root)return;
    const header=accordionHeader(id);
    if(header)header.click();else if(root.tagName==='DETAILS')root.open=!root.open;
    root.scrollIntoView({block:'nearest',behavior:'smooth'});
  };
  const clearAudio=(id)=>{
    const buttons=document.querySelectorAll(`#${id} button`);
    const clear=Array.from(buttons).find(b=>!b.disabled&&/^(Clear|Xóa|Remove Audio|Xóa âm thanh)$/i.test(b.getAttribute('aria-label')||b.getAttribute('title')||''));
    if(clear)clear.click();
  };
  const toggleKeyboardHelp=()=>{
    let dialog=document.getElementById('keyboard-shortcuts-dialog');
    if(dialog?.open){dialog.close();return;}
    if(!dialog){
      const source=document.querySelector('#keyboard-shortcuts .prose');
      if(!source)return;
      dialog=document.createElement('dialog');
      dialog.id='keyboard-shortcuts-dialog';
      dialog.setAttribute('aria-labelledby','keyboard-shortcuts-title');
      const title=document.createElement('h2');title.id='keyboard-shortcuts-title';title.textContent='Phím tắt';
      const close=document.createElement('button');close.type='button';close.textContent='Đóng ×';
      close.setAttribute('aria-label','Đóng bảng phím tắt');close.onclick=()=>dialog.close();
      const content=source.cloneNode(true);content.removeAttribute('id');
      dialog.append(close,title,content);document.body.append(dialog);
      dialog.addEventListener('click',event=>{if(event.target===dialog){const r=dialog.getBoundingClientRect();if(event.clientX<r.left||event.clientX>r.right||event.clientY<r.top||event.clientY>r.bottom)dialog.close();}});
    }
    dialog.showModal();
  };
  const shortcuts={
    KeyM:()=>Array.from(document.querySelectorAll('#audio-mode label')).find(label=>label.textContent.trim()==='Âm thanh đơn')?.click(),
    KeyT:()=>Array.from(document.querySelectorAll('#audio-mode label')).find(label=>label.textContent.trim()==='Trộn âm thanh')?.click(),
    Enter:()=>clickButton('#predict-button'),
    Minus:()=>clearAudio('audio-one'),Equal:()=>clearAudio('audio-two'),Digit0:()=>clickButton('#reset-button'),
    KeyU:()=>document.querySelector('#audio-one-replace input[type=file]')?.click(),
    KeyI:()=>document.querySelector('#audio-two-replace input[type=file]')?.click(),
    KeyH:()=>toggleAccordion('prediction-history'),KeyL:()=>toggleAccordion('classification-details'),
    KeyO:()=>toggleAccordion('options-banner'),KeyK:toggleKeyboardHelp,
    KeyA:()=>clickButton('#analysis-toggle'),KeyD:()=>clickButton('#theme-toggle'),
    KeyS:()=>{
      const header=accordionHeader('prediction-history');
      if(header&&(header.getAttribute('aria-expanded')==='false'||(header.getAttribute('aria-expanded')===null&&!header.classList.contains('open'))))header.click();
      requestAnimationFrame(()=>clickButton('#history-export-button'));
    },
    KeyP:()=>{
      const audio=document.querySelector('#preview-audio audio');
      if(audio){if(audio.paused)audio.play().catch(()=>{});else audio.pause();}
    }
  };
  document.addEventListener('keydown',event=>{
    if(event.defaultPrevented||event.isComposing||event.repeat)return;
    if(!event.ctrlKey||!event.altKey||event.shiftKey||event.metaKey)return;
    // Windows can report Ctrl+Alt as AltGraph; reject composed symbols rather
    // than disabling the shortcuts for that entire keyboard layout.
    if(event.key.length===1&&!/^[a-z0-9=\-]$/i.test(event.key))return;
    const action=shortcuts[event.code];if(!action)return;
    event.preventDefault();action();
  },{signal:keyboardController.signal});
  for(const id of ['audio-one','audio-two']){
    const root=document.getElementById(id);if(!root)continue;
    root.addEventListener('dragover',event=>{
      if(Array.from(event.dataTransfer?.types||[]).includes('Files')){event.preventDefault();event.stopPropagation();event.dataTransfer.dropEffect='copy';}
    },{capture:true,signal:keyboardController.signal});
    root.addEventListener('drop',event=>{
      const files=event.dataTransfer?.files;if(!files?.length)return;
      event.preventDefault();event.stopImmediatePropagation();
      const input=document.querySelector(`#${id}-replace input[type=file]`);if(!input)return;
      const transfer=new DataTransfer();transfer.items.add(files[0]);input.files=transfer.files;
      input.dispatchEvent(new Event('change',{bubbles:true}));
    },{capture:true,signal:keyboardController.signal});
  }
  for(const [selector,key] of [['#predict-button','Enter'],['#reset-button','0'],['#history-export-button','S']]){
    const button=document.querySelector(selector);
    if(button){button.title=`${button.textContent.trim()} (Ctrl + Alt + ${key})`;button.setAttribute('aria-keyshortcuts',`Control+Alt+${key}`);}
  }
  const installedPlayers=new WeakSet();
  const playerIcon=(name)=>{
    const paths={
      volume:'<path d="M11 5 6 9H3v6h3l5 4z"/><path d="M15 8a6 6 0 0 1 0 8m3-11a10 10 0 0 1 0 14"/>',
      back:'<path d="m11 5-8 7 8 7V5Zm10 0-8 7 8 7V5Z" fill="currentColor"/>',
      play:'<path d="m6 3 15 9-15 9V3Z" fill="currentColor"/>',
      pause:'<path d="M7 4v16M17 4v16" stroke-width="5"/>',
      forward:'<path d="m3 5 8 7-8 7V5Zm10 0 8 7-8 7V5Z" fill="currentColor"/>',
      loop:'<path d="M3 11a9 9 0 1 1 2 7M3 4v7h7"/>'
    };
    return `<svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths[name]}</svg>`;
  };
  const installTransport=(audio)=>{
    const previous=audio.parentElement.querySelector('.urban-transport');
    if(previous)previous.remove();
    const bar=document.createElement('div');bar.className='urban-transport';
    bar.setAttribute('role','group');bar.setAttribute('aria-label','Điều khiển phát âm thanh');
    const button=(icon,label)=>{
      const b=document.createElement('button');b.type='button';b.innerHTML=playerIcon(icon);
      b.title=label;b.setAttribute('aria-label',label);bar.append(b);return b;
    };
    const volume=button('volume','Âm lượng');
    const level=document.createElement('input');level.type='range';level.min='0';level.max='1';level.step='.05';level.value=String(audio.volume);
    level.className='urban-volume';level.hidden=true;level.setAttribute('aria-label','Mức âm lượng');
    bar.append(level);volume.setAttribute('aria-expanded','false');
    volume.onclick=()=>{level.hidden=!level.hidden;volume.setAttribute('aria-expanded',String(!level.hidden));};
    level.oninput=()=>{audio.volume=Number(level.value);audio.muted=audio.volume===0;};
    const speed=document.createElement('select');speed.className='urban-speed';speed.title='Tốc độ phát';speed.setAttribute('aria-label','Tốc độ phát');
    [.5,.75,1,1.25,1.5,2].forEach(rate=>{const o=document.createElement('option');o.value=String(rate);o.textContent=rate+'x';o.selected=rate===audio.playbackRate;speed.append(o);});
    speed.onchange=()=>{audio.playbackRate=Number(speed.value);};bar.append(speed);
    button('back','Tua lùi 5 giây').onclick=()=>{audio.currentTime=Math.max(0,audio.currentTime-5);};
    const play=button('play','Phát');play.classList.add('urban-play');
    play.onclick=()=>{if(audio.paused)audio.play().catch(()=>{});else audio.pause();};
    button('forward','Tua tới 5 giây').onclick=()=>{if(Number.isFinite(audio.duration))audio.currentTime=Math.min(audio.duration,audio.currentTime+5);};
    const loop=button('loop','Nghe lặp lại');loop.setAttribute('aria-pressed',String(audio.loop));
    loop.onclick=()=>{audio.loop=!audio.loop;loop.setAttribute('aria-pressed',String(audio.loop));};
    const time=document.createElement('span');time.className='urban-play-time';bar.append(time);
    const format=value=>{const n=Number.isFinite(value)?Math.floor(value):0;return `${Math.floor(n/60)}:${String(n%60).padStart(2,'0')}`;};
    const sync=()=>{
      const label=audio.paused?'Phát':'Tạm dừng';
      if(play.getAttribute('aria-label')!==label){play.innerHTML=playerIcon(audio.paused?'play':'pause');play.setAttribute('aria-label',label);play.title=label;}
      const stamp=`${format(audio.currentTime)} / ${format(audio.duration)}`;
      if(time.textContent!==stamp)time.textContent=stamp;
    };
    ['play','pause','ended','timeupdate','loadedmetadata','durationchange'].forEach(event=>audio.addEventListener(event,sync));
    audio.classList.add('urban-native-audio');audio.insertAdjacentElement('afterend',bar);sync();
  };
  const installWavePlayers=()=>{
    document.querySelectorAll('.urban-waveform[data-player-id]').forEach(wave=>{
      const id=wave.dataset.playerId;
      const audio=document.getElementById(id)?.querySelector('audio');
      if(!audio||installedPlayers.has(audio))return;
      installedPlayers.add(audio);
      installTransport(audio);
      const sync=()=>{
        const ratio=Number.isFinite(audio.duration)&&audio.duration>0?audio.currentTime/audio.duration:0;
        const current=document.querySelector(`.urban-waveform[data-player-id="${id}"]`);
        if(!current)return;
        current.setAttribute('aria-valuenow',String(Math.round(ratio*100)));
        const bars=current.querySelectorAll('rect');
        bars.forEach((bar,index)=>bar.style.fill=index/bars.length<ratio?'#7419df':'#9ca3af');
      };
      ['timeupdate','seeked','ended','loadedmetadata'].forEach(event=>audio.addEventListener(event,sync));
      sync();
    });
  };
  document.addEventListener('click',event=>{
    const wave=event.target.closest?.('.urban-waveform');
    if(!wave)return;
    const audio=document.getElementById(wave.dataset.playerId)?.querySelector('audio');
    if(!audio||!Number.isFinite(audio.duration))return;
    const bounds=wave.getBoundingClientRect();
    audio.currentTime=Math.max(0,Math.min(1,(event.clientX-bounds.left)/bounds.width))*audio.duration;
  });
  document.addEventListener('keydown',event=>{
    const wave=event.target.closest?.('.urban-waveform');if(!wave)return;
    const audio=document.getElementById(wave.dataset.playerId)?.querySelector('audio');
    if(!audio||!Number.isFinite(audio.duration))return;
    if(['ArrowLeft','ArrowRight','Home','End',' ','Enter'].includes(event.key))event.preventDefault();
    if(event.key==='ArrowLeft')audio.currentTime=Math.max(0,audio.currentTime-5);
    if(event.key==='ArrowRight')audio.currentTime=Math.min(audio.duration,audio.currentTime+5);
    if(event.key==='Home')audio.currentTime=0;
    if(event.key==='End')audio.currentTime=audio.duration;
    if(event.key===' '||event.key==='Enter'){if(audio.paused)audio.play().catch(()=>{});else audio.pause();}
  });

  const dictionary = {
    'Drop Audio Here': 'Thả tệp âm thanh tại đây',
    'Drop audio here': 'Thả tệp âm thanh tại đây',
    'Click to Upload': 'Bấm để tải lên',
    'Click to upload': 'Bấm để tải lên',
    'or': 'hoặc',
    '- or -': 'hoặc',
    'Upload': 'Tải lên',
    'Record': 'Ghi âm',
    'Stop': 'Dừng',
    'Clear': 'Xóa',
    'Download': 'Tải xuống',
    'Record from microphone': 'Ghi âm từ micro',
    'Start recording': 'Bắt đầu ghi âm',
    'Stop recording': 'Dừng ghi âm',
    'Playback': 'Phát âm thanh',
    'Error': 'Lỗi',
    'Retry': 'Thử lại',
    'Loading': 'Đang tải',
    'Processing': 'Đang xử lý',
    'Use microphone': 'Dùng micro',
    'Microphone': 'Micro',
    'Select audio input': 'Chọn thiết bị ghi âm',
    'Remove Audio': 'Xóa âm thanh',
    'Edit': 'Chỉnh sửa',
    'Copy': 'Sao chép',
    'Fullscreen': 'Toàn màn hình'
  };

  const translate = () => {
    installWavePlayers();
    for (const id of ['audio-one', 'audio-two']) {
      const source = document.getElementById(id);
      const mic = source && Array.from(source.querySelectorAll('button')).find(button =>
        /^(Record|Record audio|Record from microphone|Use microphone|Microphone|Ghi âm|Ghi âm từ micro|Dùng micro|Micro)$/.test(button.getAttribute('aria-label') || button.title || ''));
      if (mic && !mic.parentElement.querySelector('.urban-realtime-button')) {
        const button = document.createElement('button');
        button.type = 'button'; button.className = 'urban-realtime-button';
        button.title = 'Nhận diện real time'; button.setAttribute('aria-label', button.title);
        button.setAttribute('aria-controls', 'realtime-panel');
        button.innerHTML = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><path d="M4 10v4m4-7v10m4-14v18m4-14v10m4-7v4"/></svg>';
        button.onclick = () => document.querySelector('#realtime-toggle')?.click();
        mic.after(button);
      }
    }
    const root = host();
    if (!root) return;
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    let node;
    while ((node = walker.nextNode())) {
      if (['SCRIPT', 'STYLE', 'TEXTAREA'].includes(node.parentElement?.tagName)) continue;
      const text = node.textContent.trim();
      if (dictionary[text]) node.textContent = node.textContent.replace(text, dictionary[text]);
    }
    root.querySelectorAll('[aria-label],[title]').forEach(el => {
      for (const attr of ['aria-label', 'title']) {
        const text = el.getAttribute(attr);
        if (dictionary[text]) el.setAttribute(attr, dictionary[text]);
      }
    });

    const btn = document.querySelector('#theme-toggle');
    const isDark = document.documentElement.classList.contains('dark') || document.body.classList.contains('dark');
    if (btn && !btn.querySelector('.theme-icon')) {
      btn.innerHTML = isDark
        ? '<span class="theme-icon" title="Chuyển sang giao diện sáng">☀️</span>'
        : '<span class="theme-icon" title="Chuyển sang giao diện tối">🌙</span>';
      btn.setAttribute('aria-label', isDark ? 'Chuyển sang giao diện sáng' : 'Chuyển sang giao diện tối');
    }
  };

  let pending = false;
  new MutationObserver(() => {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => {
      translate();
      pending = false;
    });
  }).observe(host() || document.body, { childList: true, subtree: true });

  translate();
}
