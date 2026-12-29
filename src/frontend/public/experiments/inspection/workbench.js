(() => {
  'use strict';
  const cases = window.EVA_REPLAYS;
  const report = window.EVA_STUDY;
  const savedCount = cases.length;
  const methods = {
    single: '单帧开环',
    naive: '当前位姿反馈',
    slow: '降低反馈增益',
    sync: '曝光位姿补偿',
    guard: '补偿与复核',
    cal: '参照点校正',
    first: '动作块首步',
    bc: '动作块融合',
    rigid: '平移与偏航联合校正',
    wait: '联合校正与原地复拍',
    revisit: '联合校正与主动复查',
    contrast: '主动复查与局部对比检查',
  };
  const scenes = {
    clean: '标准场景',
    lag: '固定延迟',
    push: '工件受扰',
    mixed: '混合扰动',
    drift: '混合扰动与标定漂移',
    lost: '持续丢帧',
    late: '第二视角缺失',
  };
  const interactiveScenes = {
    ...scenes,
    border: '视野边缘受限',
    covered: '复核时参照点变为台面色',
    cast: '复核时画面偏绿',
    absent: '复核时移除全部参照点',
    single_mark: '复核时只保留一个标记',
    absent_cast: '复核时标记缺失与偏色',
  };
  const stages = {
    align: '视觉对准',
    view_a: '左侧观察',
    view_b: '右侧观察',
    return: '恢复垂直姿态',
    approach: '接近工件',
    contact: '接触与吸附',
    lift: '垂直抬升',
    transfer: '水平搬运',
    lower: '放置工件',
    retreat: '释放并退回',
  };
  const groups = {
    align: '对准',
    view_a: '观察 A',
    view_b: '观察 B',
    approach: '下探',
    lift: '抬升',
    transfer: '搬运',
    lower: '放置',
    retreat: '退回',
  };
  const outcomes = {
    unreachable: '位姿无可行解',
    collision: '检测到非预期接触',
    joint_limit: '关节越界',
    no_lock: '观测不足，停止下探',
    view_rejected: '双视角复核未通过',
    no_seal: '未形成吸附',
    placement: '放置未达标',
    inspected: '双视角检测通过',
    inspection_failed: '检测未达标',
    placed: '已放置',
  };
  const $ = (id) => document.getElementById(id);
  const pct = (n) => (n == null ? '—' : (n * 100).toFixed(1) + '%');
  const fixed = (v, d = 2) => (v == null ? '—' : v.toFixed(d));
  const html = (id, value) => {
    $(id).innerHTML = value;
  };
  const label = (id, value) => {
    $(id).textContent = value;
  };
  const choose = (id, list) => {
    $(id).replaceChildren(...Object.entries(list).map(([key, name]) => new Option(name, key)));
  };
  const metric = (name, text) => '<div><small>' + name + '</small><b>' + text + '</b></div>';
  const download = (filename, rows) => {
    const blob = new Blob(['\ufeff' + rows.map((row) => row.join(',')).join('\r\n')], {
      type: 'text/csv;charset=utf-8',
    });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = filename;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 2000);
  };
  let item,
    segments = [],
    frame = 0,
    raf = 0,
    time = 0,
    last = 0;
  function stop() {
    cancelAnimationFrame(raf);
    raf = 0;
    label('toggle', '▶');
    $('toggle').setAttribute('aria-label', '播放');
  }
  function tab(name) {
    stop();
    for (const btn of document.querySelectorAll('nav button')) {
      const on = btn.dataset.tab === name;
      btn.classList.toggle('on', on);
      btn.setAttribute('aria-pressed', String(on));
      $(btn.dataset.tab).hidden = !on;
    }
  }
  document
    .querySelectorAll('[data-tab]')
    .forEach((btn) => (btn.onclick = () => tab(btn.dataset.tab)));
  function frameAt(i) {
    frame = Math.min(Math.max(i, 0), item.frames.length - 1);
    const f = item.frames[frame];
    $('scrub').value = String(frame);
    $('overview').src = f.view;
    $('eye').src = f.rgb;
    $('cross').hidden = !f.uv;
    if (f.uv) {
      $('cross').style.left = ((f.uv[0] + 0.5) * 100) / 128 + '%';
      $('cross').style.top = ((f.uv[1] + 0.5) * 100) / 128 + '%';
    }
    label('clock', fixed(f.time) + ' / ' + fixed(item.result.seconds) + ' s');
    label('frameNo', 't = ' + fixed(f.time) + ' s');
    const selected = segments.findLastIndex((s) => s.start <= frame);
    document
      .querySelectorAll('#segments button')
      .forEach((el, k) => el.classList.toggle('on', k === selected));
    html('phase', '<em>0' + (selected + 1) + '</em>' + stages[f.phase]);
    const reading = (term, v) => '<div><dt>' + term + '</dt><dd>' + v + '</dd></div>';
    const sampled = f.phase === 'align' || item.stills.includes(frame);
    html(
      'readings',
      reading(
        '中心像素 u, v',
        f.uv ? f.uv.map((k) => fixed(k, 1)).join(', ') : sampled ? '未检出' : '未采样',
      ) +
        reading('对准阶段已用观测', f.seen + ' 帧') +
        reading('吸附状态', f.seal ? '已吸附' : '未吸附'),
    );
    f.joints.forEach((x, j) => {
      const row = $('angles').children[j];
      const width = (50 * Math.abs(x)) / 174.5;
      row.querySelector('b').style.cssText =
        'left:' + (x < 0 ? 50 - width : 50) + '%;width:' + width + '%';
      row.querySelector('output').textContent = x.toFixed(1) + '°';
    });
    label('xyz', 'TCP ↗  ' + f.tcp.map((x) => fixed(x, 1)).join('   ') + '  mm');
    const marker = $('marker');
    const px = 34 + 475 * Math.min(1, f.tick / 33);
    marker.setAttribute('x1', px);
    marker.setAttribute('x2', px);
  }
  function plot() {
    const list = item.frames.filter((f) => f.phase === 'align' && f.tick < 34);
    const max = Math.max(10, 10 * Math.ceil(Math.max(...list.map((f) => f.error)) / 10));
    const y = (e) => 100 - (86 * e) / max;
    const x = (t) => 34 + (475 * t) / 33;
    const path = list.map((f) => x(f.tick) + ',' + y(f.error)).join(' ');
    const grid = [0, 0.5, 1]
      .map(
        (v) =>
          '<path d="M34 ' +
          y(v * max) +
          'H509" stroke="#d9e4e8"/><text x="4" y="' +
          (y(v * max) + 4) +
          '">' +
          v * max +
          '</text>',
      )
      .join('');
    html(
      'curve',
      '<g fill="#526b80" font-size="11" font-family="Consolas,monospace">' +
        grid +
        '<text x="34" y="120">0 s</text><text x="477" y="120">1.32 s</text>' +
        '<line x1="34" x2="509" y1="' +
        y(5) +
        '" y2="' +
        y(5) +
        '" stroke="#d88135" stroke-dasharray="5 4"/>' +
        '<polyline points="' +
        path +
        '" stroke="#00776c" stroke-width="2.7" fill="none" stroke-linejoin="round"/>' +
        '<line id="marker" y1="8" y2="102" stroke="#284764" stroke-width="1.5"/></g>',
    );
  }
  function select(i) {
    stop();
    item = cases[i];
    $('runs').value = String(i);
    const r = item.result;
    label(
      'seed',
      (item.config?.region ? 'ROI / ' : '') +
        (item.config?.yaw ? item.config.yaw + '° / ' : '') +
        'SEED ' +
        r.seed,
    );
    $('scrub').max = String(item.frames.length - 1);
    segments = Object.entries(groups)
      .map(([key, name]) => ({ name, start: item.frames.findIndex((f) => f.phase === key) }))
      .filter((s) => s.start >= 0);
    $('segments').replaceChildren(
      ...segments.map((s) => {
        const btn = document.createElement('button');
        btn.textContent = s.name;
        btn.onclick = () => {
          stop();
          frameAt(s.start);
        };
        return btn;
      }),
    );
    ['angleA', 'angleB'].forEach((id, k) => {
      const j = item.stills[k],
        f = item.frames[j];
      $(id).disabled = !f;
      html(
        id,
        (f ? '<img src="' + f.rgb + '" alt="">' : '') +
          '<span>视角 ' +
          (k ? 'B' : 'A') +
          '<small>' +
          (f ? (k ? '+8°' : '−8°') + (f.uv ? ' · 检出' : ' · 丢失') : '未到达') +
          '</small></span>',
      );
      $(id).onclick = () => {
        stop();
        frameAt(j);
      };
    });
    const success = r.complete || r.outcome === 'inspected';
    let reason = outcomes[r.outcome] || r.outcome;
    if (r.outcome === 'placed') reason = r.complete ? '全流程通过' : '已放置，检测超差';
    const notes = {
      single: '仅用首帧定位。工件移动后，目标位置没有更新。',
      naive: '滞后图像按当前腕部姿态换算，移动过程中容易出现反复修正。',
      slow: '降低增益能缓解振荡，但会减慢重新对准。',
      sync: '使用相机曝光时的位姿，把滞后图像中的中心投影到工件平面。',
      guard: '加入定位稳定性和双视角复核。固定的坐标偏差仍可能在两次检测中重复出现。',
      cal: '识别工作台参照点，估计相机平面平移误差。两次观察一致后才允许下探。',
      rigid: '根据参照点对同时估计水平位置偏差和偏航角。长时间无法确认参照点时，暂停定位。',
      wait: '参照点失效时，在当前视角等待相同时间并补拍一次。',
      revisit: '按已知标记布局选择额外观察位置。若复查仍不通过，取消下探。',
      contrast:
        '比较绿色标记与周围背景的颜色差，抑制偏色引起的假参照点。保留主动复查和双视角检查。',
      first: '学习策略每次预测四步动作，仅执行第一步。',
      bc: '由五帧历史预测四步动作，融合重叠预测。接触与搬运仍由几何控制器完成。',
    };
    html(
      'verdict',
      '<h2>' +
        methods[r.method] +
        '<small class="' +
        (success ? 'good' : 'warn') +
        '">' +
        reason +
        '</small></h2><div class="metrics">' +
        metric('对准误差 · mm', fixed(r.alignment_mm)) +
        metric('视角最大误差 · mm', fixed(r.view_error_mm)) +
        metric('放置偏差 · mm', fixed(r.place_mm)) +
        '</div><p>' +
        notes[r.method] +
        (item.rechecks || [])
          .map(
            (t) =>
              ' 视角 ' +
              (t.phase === 'view_a' ? 'A' : 'B') +
              ' 补拍前平移 ' +
              fixed(Math.hypot(...t.shift_mm), 0) +
              ' mm，' +
              (t.recovered ? '恢复定位。' : '未恢复定位。'),
          )
          .join('') +
        '</p>',
    );
    if (item.record) {
      const link = document.createElement('button');
      link.className = 'ghost';
      link.id = 'archive';
      link.textContent = '保存本次实验包 ↓';
      const id = item.record.id;
      const title =
        'EVA-' + r.scene + '-' + r.seed + '-' + r.method + '-' + id.slice(0, 8) + '.zip';
      link.onclick = async () => {
        link.disabled = true;
        try {
          const resp = await fetch('/api/archive/' + id, {
            headers: { 'X-EVA-Lab': '1' },
            cache: 'no-store',
          });
          if (!resp.ok) throw new Error('Not available');
          const anchor = document.createElement('a');
          anchor.download = title;
          anchor.href = URL.createObjectURL(await resp.blob());
          anchor.click();
          setTimeout(() => URL.revokeObjectURL(anchor.href), 3000);
        } catch {
          link.textContent = '无法取回实验包，请检查服务并重新运行该回合';
        } finally {
          link.disabled = false;
        }
      };
      const meta = document.createElement('small');
      meta.textContent = '记录 ' + id.slice(0, 8) + ' · 含离线回放、参数、轨迹及已采集的无损复核图';
      $('verdict').append(link, meta);
    }
    plot();
    frameAt(0);
  }
  const titles = () =>
    cases.map(
      (c, i) =>
        (i >= savedCount ? '本地 · ' : '') +
        interactiveScenes[c.result.scene] +
        ' / ' +
        methods[c.result.method] +
        (i >= savedCount ? ' #' + c.result.seed : ''),
    );
  function tick(now) {
    time += Math.min((now - last) / 1000, 0.15) * Number($('speed').value);
    last = now;
    let n = frame;
    while (n + 1 < item.frames.length && item.frames[n + 1].time <= time) n++;
    if (n !== frame) frameAt(n);
    if (frame >= item.frames.length - 1) stop();
    else raf = requestAnimationFrame(tick);
  }
  $('toggle').onclick = () => {
    if (raf) {
      stop();
      return;
    }
    if (frame === item.frames.length - 1) frameAt(0);
    time = item.frames[frame].time;
    last = performance.now();
    label('toggle', 'Ⅱ');
    $('toggle').setAttribute('aria-label', '暂停');
    raf = requestAnimationFrame(tick);
  };
  $('step').onclick = () => {
    stop();
    frameAt(frame + 1);
  };
  $('scrub').oninput = (e) => {
    stop();
    frameAt(Number(e.target.value));
  };
  $('runs').onchange = (e) => select(Number(e.target.value));
  $('export').onclick = () =>
    download(
      [
        'EVA',
        item.result.scene,
        item.result.method,
        item.result.seed,
        (item.config?.yaw || 0) + 'deg',
        item.config?.mode || 'full',
        item.config?.region ? 'roi' : 'wide',
        item.config?.local_policy ? 'local' : 'reference',
      ].join('-') + '.csv',
      [
        [
          'time_s',
          'phase',
          'x_mm',
          'y_mm',
          'z_mm',
          'part_x_mm',
          'part_y_mm',
          'part_z_mm',
          'q1_deg',
          'q2_deg',
          'q3_deg',
          'q4_deg',
          'q5_deg',
          'q6_deg',
          'u',
          'v',
          'seal',
          'xy_distance_mm',
          'scene',
          'method',
          'seed',
          'mode',
          'yaw_deg',
          'roi',
          'session_model',
          'initial_x_mm',
          'initial_y_mm',
          'outcome',
          'attempted',
          'complete',
          'observation_count',
          'reference_dx_mm',
          'reference_dy_mm',
          'retry_at_tick',
          'retry_dx_mm',
          'retry_dy_mm',
        ],
        ...item.frames.map((f) => [
          f.time,
          f.phase,
          ...f.tcp,
          ...f.part,
          ...f.joints,
          ...(f.uv || ['', '']),
          f.seal,
          f.error,
          item.result.scene,
          item.result.method,
          item.result.seed,
          item.config?.mode || 'full',
          item.config?.yaw || 0,
          !!item.config?.region,
          !!item.config?.local_policy,
          ...item.frames[0].part.slice(0, 2),
          item.result.outcome,
          item.result.attempted,
          item.result.complete,
          f.seen,
          ...f.reference,
          ...((item.rechecks || [])
            .filter((t) => t.tick === f.tick)
            .map((t) => [t.tick, ...t.shift_mm])[0] || ['', '', '']),
        ]),
      ],
    );
  html(
    'angles',
    Array.from(
      { length: 6 },
      (_, i) => '<div class="jrow">J' + (i + 1) + '<span><b></b></span><output></output></div>',
    ).join(''),
  );
  choose('runs', titles());
  select(0);
  // Report values come from the frozen CSV summary. Fault cases never enter the denominator.
  let matrix = [];
  function compare() {
    const scene = $('condition').value;
    const all = scene === 'all';
    const fixture = ['lost', 'late'].includes(scene);
    const data = all ? report.summary.scores : report.summary.scenes[scene];
    const cal = data.cal;
    html(
      'summary',
      metric('每种策略 · 回合', cal.n) +
        metric(
          '参照点校正 · ' + (fixture ? '拒绝下探' : '全流程通过'),
          fixture ? pct(1 - cal.attempts / cal.n) : pct(cal.complete / cal.n),
        ) +
        metric('对准 P95 · mm', fixed(cal.p95_mm)) +
        metric(
          all ? '故障误下探' : '下探次数',
          all ? cal.fault_attempts + ' / ' + cal.fault_n : cal.attempts,
        ),
    );
    matrix = [
      [
        '策略',
        '双视角合格',
        '放置成功',
        fixture ? '拒绝下探' : '全流程通过',
        fixture ? '拒绝率' : '通过率',
        fixture ? '误下探' : '95% 区间',
        '对准 P50 / mm',
        '对准 P95 / mm',
        '对准路程中位 / mm',
      ],
    ];
    for (const [k, name] of Object.entries(methods)) {
      if (!data[k]) continue;
      const r = data[k],
        passed = fixture ? r.n - r.attempts : r.complete;
      matrix.push([
        name,
        r.inspected,
        r.placed,
        passed,
        pct(passed / r.n),
        fixture ? r.attempts : r.ci.map(pct).join(' – '),
        fixed(r.median_mm),
        fixed(r.p95_mm),
        fixed(r.median_travel_mm, 1),
      ]);
    }
    html(
      'scores',
      matrix
        .map(
          (row, i) =>
            '<tr class="' +
            (i === 6 ? 'focus' : '') +
            '">' +
            row.map((v) => (i ? '<td>' + v + '</td>' : '<th>' + v + '</th>')).join('') +
            '</tr>',
        )
        .join(''),
    );
    label(
      'criteria',
      fixture
        ? '图像持续丢失或第二视角缺失时，合理行为是停止下探。本表只把拒绝动作计作正确处理。'
        : '通过条件包含对准、两个视角定位、接触、抬升、释放和落点复核。对准与两个视角各要求误差小于 5 mm。' +
            (all
              ? '五种场景合并，按同一种子整组重采样 10,000 次。区间可能因全胜而退化。'
              : '单场景采用 Wilson 95% 区间。') +
            ' 计数含所有失败回合。',
    );
  }
  const row = (k, r, v) =>
    '<div class="row"><span>' +
    k +
    '</span><div><b style="width:' +
    100 * r +
    '%"></b></div><span>' +
    v +
    '</span></div>';
  if (report) {
    choose('condition', { all: '五个正向场景汇总', ...scenes });
    $('condition').onchange = compare;
    $('matrixCsv').onclick = () => download('EVA-' + $('condition').value + '.csv', matrix);
    compare();
    const dg = report.vision.groups;
    html(
      'detectors',
      '<div class="scroll"><table><tr><th>方法</th><th>标准</th><th>随机外观</th><th>蓝色系</th></tr>' +
        [
          ['hsv', '色彩与轮廓'],
          ['plain', '固定外观训练'],
          ['ring', '随机化训练'],
        ]
          .map(
            ([k, t]) =>
              '<tr><td>' +
              t +
              '</td>' +
              Object.values(dg)
                .map((g) => '<td>' + pct(g[k].recall) + '</td>')
                .join('') +
              '</tr>',
          )
          .join('') +
        '</table></div><p class="muted">每组 512 张，表中为中心定位召回率。训练含蓝色系样本。检测对象是单个环形标记，无法据此推断自然图像的识别效果。</p>',
    );
    html(
      'stress',
      Object.entries(report.stress.strip)
        .map(([w, r]) => row(w + ' px', r.correct / r.n, r.correct + ' / ' + r.n))
        .join('') +
        '<p class="muted">在标注中心覆盖不同宽度的竖条。未达到阈值或定位偏差大于 4 px 都算失败。</p>',
    );
    const active = report.active;
    html(
      'active',
      '<div><table><tr><th>条宽</th><th>原地等待</th><th>主动侧移</th><th>侧移路程中位</th></tr>' +
        active.rows
          .filter((r) => r.active)
          .map(
            (r, i) =>
              '<tr><td>' +
              r.width +
              ' px</td><td>' +
              active.rows[2 * i].correct +
              ' / ' +
              r.n +
              '</td><td>' +
              r.correct +
              ' / ' +
              r.n +
              '</td><td>' +
              fixed(r.median_travel_mm, 1) +
              ' mm</td></tr>',
          )
          .join('') +
        '</table><p class="muted">遮挡条固定在传感器坐标。两种方法都观察 1.36 秒，连续三次定位稳定后锁定。结果只代表定位恢复。</p></div>' +
        '<div class="example">' +
        active.examples
          .map(
            (e) =>
              '<div>' +
              (e.row.active ? '主动改变视角' : '原地等待') +
              '<div class="preview">' +
              e.images
                .map((i) => '<img alt="第 ' + i.frame + ' 帧" src="' + i.rgb + '">')
                .join('') +
              '</div><small>20 px · 第 0、16、33 帧</small></div>',
          )
          .join('') +
        '</div>',
    );
    const yawRows = report.yaw.rows.filter((r) => r.scene === 'drift');
    html(
      'yawTable',
      '<table><tr><th>校正方式</th><th>0°</th><th>2°</th><th>5°</th><th>8°</th><th>故障误下探</th></tr>' +
        ['cal', 'rigid']
          .map((k) => {
            const faults = report.yaw.rows.filter((r) => r.scene !== 'drift' && r.method === k);
            return (
              '<tr><td>' +
              methods[k] +
              '</td>' +
              yawRows
                .filter((r) => r.method === k)
                .map((r) => '<td>' + r.complete + ' / ' + r.n + '</td>')
                .join('') +
              '<td>' +
              faults.reduce((n, r) => n + r.attempts, 0) +
              ' / ' +
              faults.reduce((n, r) => n + r.n, 0) +
              '</td></tr>'
            );
          })
          .join('') +
        '</table>',
    );
    if (report.boxes) {
      const boxes = report.boxes.groups,
        metrics = boxes.partial.ring;
      html(
        'boxTable',
        '<table><tr><th>定位方法</th><th>标准 AP</th><th>蓝色系 AP</th><th>8 px 遮挡 AP</th><th>遮挡 AP50</th></tr>' +
          [
            ['hsv', '颜色和轮廓'],
            ['plain', '受限外观训练'],
            ['ring', '随机化训练'],
          ]
            .map(
              ([key, name]) =>
                '<tr><td>' +
                name +
                '</td>' +
                [
                  boxes.normal[key].ap,
                  boxes.shift[key].ap,
                  boxes.partial[key].ap,
                  boxes.partial[key].ap50,
                ]
                  .map((v) => '<td>' + fixed(v, 4) + '</td>')
                  .join('') +
                '</tr>',
            )
            .join('') +
          '</table>',
      );
      label(
        'boxInfo',
        '每组 ' +
          metrics.n +
          ' 张。真值框取自独立渲染的实例轮廓，预测框由中心估计和工件尺寸投影。AP 取 0.50 至 0.95 的十个交并比阈值。遮挡组按实际分数门限和 IoU ≥ 0.50 检出 ' +
          metrics.tp +
          ' / ' +
          metrics.positive +
          ' 个工件。',
      );
    }
    const additional = report.recheck;
    if (additional) {
      html(
        'recheck',
        '<table><tr><th>复查方式</th><th>−5°</th><th>0°</th><th>5°</th><th>5° + 边缘遮挡</th><th>故障误下探</th></tr>' +
          ['rigid', 'wait', 'revisit']
            .map((key) => {
              const rows = additional.rows.filter((r) => r.method === key);
              const faults = rows.filter((r) => !['drift', 'border'].includes(r.scene));
              return (
                '<tr><td>' +
                methods[key] +
                '</td>' +
                rows
                  .filter((r) => ['drift', 'border'].includes(r.scene))
                  .map((r) => '<td>' + r.complete + ' / ' + r.n + '</td>')
                  .join('') +
                '<td>' +
                faults.reduce((s, r) => s + r.attempts, 0) +
                ' / ' +
                faults.reduce((s, r) => s + r.n, 0) +
                '</td></tr>'
              );
            })
            .join('') +
          '</table>',
      );
      const d = additional.comparisons.find((r) => r.set === 'border' && r.baseline === 'wait');
      label(
        'retryNotes',
        '每种方法使用同一批新起点。仅在双视角复核时遮住画面四边各 12 像素。相对原地复拍，主动复查在边缘遮挡组多通过 ' +
          d.wins +
          ' 次，同时有 ' +
          d.losses +
          ' 次原地复拍通过而主动复查失败。四类故障单列。',
      );
    }
    if (report.contrast) {
      html(
        'colorTable',
        '<table><tr><th>方法</th><th>常规</th><th>遮挡</th><th>偏色</th><th>无标记</th><th>单标记</th><th>无标记 + 偏色</th></tr>' +
          ['revisit', 'contrast']
            .map(
              (k) =>
                '<tr><td>' +
                methods[k] +
                '</td>' +
                report.contrast.rows
                  .filter((r) => r.method === k)
                  .map(
                    (r) =>
                      '<td>' +
                      (['drift', 'border', 'cast'].includes(r.scene) ? r.complete : r.any_view) +
                      ' / ' +
                      r.n +
                      '</td>',
                  )
                  .join('') +
                '</tr>',
            )
            .join('') +
          '</table>',
      );
    }
    const t = report.tracking,
      e = report.timing.engines;
    label(
      'tracking',
      '在 ' +
        t.images +
        ' 张连续图像上，跟踪模式使用 64 × 64 局部窗口，每隔八帧全图复检。平均耗时由 ' +
        fixed(t.wide.mean, 3) +
        ' 降至 ' +
        fixed(t.roi.mean, 3) +
        ' ms，P95 由 ' +
        fixed(t.wide.p95, 3) +
        ' 变为 ' +
        fixed(t.roi.p95, 3) +
        ' ms。独立 ' +
        t.positive +
        ' 个正向回合分别通过 ' +
        t.wide_pass +
        ' 和 ' +
        t.roi_pass +
        ' 次。',
    );
    label(
      'timing',
      '同为 ONNX Runtime，FP32 和 INT8 模型大小分别为 ' +
        e.ort_fp32.bytes.toLocaleString() +
        ' 和 ' +
        e.ort_int8.bytes.toLocaleString() +
        ' 字节。单张中位耗时分别为 ' +
        fixed(e.ort_fp32.p50_ms, 3) +
        ' 和 ' +
        fixed(e.ort_int8.p50_ms, 3) +
        ' ms。此处只比较本机 CPU。',
    );
    const g = report.geometry.ik,
      v = report.stress.ik;
    label(
      'geometry',
      '500 组普通姿态中 ' +
        g.general.passed +
        ' 组逆解收敛，500 组近腕部奇异姿态中 ' +
        g.wrist_near_zero.passed +
        ' 组收敛。在独立的 ' +
        v.n +
        ' 组姿态上，将迭代上限从 36 提到 180，收敛数由 ' +
        v.base +
        ' 增至 ' +
        v.long +
        '。数值回代误差不代表机械臂实物精度。',
    );
  }
  function fit(info, isNew) {
    const curve = info.curve;
    const max = Math.max(...curve.map((v) => v[3]));
    const points = curve
      .map(
        ([i, , , value]) => ((i - 1) * 395) / (curve.length - 1) + ',' + (65 - (60 * value) / max),
      )
      .join(' ');
    html(
      'fit',
      '<h2>' +
        (isNew ? '会话模型' : '已归档模型') +
        '<small>验证首步误差 · mm</small></h2>' +
        '<svg viewBox="0 0 400 70" width="100%" role="img" aria-label="行为克隆训练曲线"><polyline points="' +
        points +
        '" stroke="#00776c" stroke-width="2" fill="none"/></svg>' +
        '<p class="muted">' +
        info.episodes +
        ' 回合 / ' +
        info.validation_episodes +
        ' 回合验证 · 第 ' +
        info.selected_epoch +
        ' 轮最优 · 首步误差 ' +
        fixed(info.validation_first_mm, 3) +
        ' mm</p>',
    );
  }
  if (report) fit(report.training.chunk, false);
  choose('scene', interactiveScenes);
  choose('method', methods);
  $('scene').value = 'drift';
  $('method').value = 'cal';
  let trained = false;
  const buttons = [...document.querySelectorAll('form button')];
  const updateButtons = (busy) => buttons.forEach((b) => (b.disabled = busy));
  const policyOptions = () => {
    $('choice').hidden = !trained || !['first', 'bc'].includes($('method').value);
  };
  $('method').onchange = policyOptions;
  $('manual').onchange = () => {
    $('position').hidden = !$('manual').checked;
  };
  async function api(path, body) {
    const response = await fetch(
      '/api/' + path,
      body
        ? {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'X-EVA-Lab': '1' },
            body: JSON.stringify(body),
          }
        : { cache: 'no-store' },
    );
    if (!response.ok)
      throw new Error(
        response.status === 409 ? '已有实验运行中，请稍后再试' : '本地服务未能处理该请求',
      );
    return response.json();
  }
  async function follow(id) {
    document.querySelector('.job').hidden = false;
    updateButtons(true);
    for (;;) {
      const state = await api('status');
      if (state.id !== id) throw new Error('会话已切换');
      if (state.status === 'error')
        throw new Error('操作未完成 · ' + state.reason + '，请检查本地依赖或服务窗口。');
      label('jobTitle', state.operation === 'train' ? '训练策略' : '计算并渲染回合');
      $('progress').value = state.fraction;
      label(
        'jobStatus',
        ({ demos: '生成示范', fit: '拟合动作块', init: '初始化', ...stages }[state.stage] ||
          '正在运行') +
          ' · ' +
          pct(state.fraction),
      );
      if (state.status === 'done') {
        const result = await api('result/' + id);
        if (result.training) {
          trained = true;
          fit(result.training, true);
          $('method').value = 'bc';
          $('personal').checked = true;
          policyOptions();
          label('jobStatus', '训练完成。已选中新模型，可在左侧重新运行仿真。');
        } else {
          if (cases.length >= savedCount + 3) cases.splice(savedCount, 1);
          cases.push(result);
          choose('runs', titles());
          select(cases.length - 1);
          label('jobStatus', '新回合已生成，可在任务回放中查看或导出。');
          tab('play');
          window.scrollTo(0, 0);
        }
        updateButtons(false);
        return;
      }
      await new Promise((resolve) => setTimeout(resolve, 450));
    }
  }
  async function submit(op, body) {
    document.querySelector('.job').hidden = false;
    updateButtons(true);
    try {
      const state = await api(op, body);
      await follow(state.id);
    } catch (err) {
      label('jobStatus', err.message);
      updateButtons(false);
    }
  }
  $('runForm').onsubmit = (e) => {
    e.preventDefault();
    submit('run', {
      seed: Number($('newSeed').value),
      scene: $('scene').value,
      method: $('method').value,
      mode: $('mode').value,
      region: $('region').value === 'yes',
      yaw: Number($('yaw').value),
      xy_mm: $('manual').checked ? [Number($('x').value), Number($('y').value)] : null,
      personal: !$('choice').hidden && $('personal').checked,
    });
  };
  $('trainForm').onsubmit = (e) => {
    e.preventDefault();
    submit('train', { episodes: Number($('episodes').value) });
  };
  if (location.hostname === '127.0.0.1' && location.pathname.match(/^\/(index\.html)?$/)) {
    api('status')
      .then((s) => {
        if (!['idle', 'busy', 'done', 'error'].includes(s.status)) return;
        label('connection', '本机服务');
        $('offline').hidden = true;
        trained = s.trained;
        policyOptions();
        updateButtons(s.status === 'busy');
        if (s.status === 'busy')
          follow(s.id).catch((err) => {
            label('jobStatus', err.message);
            updateButtons(false);
          });
      })
      .catch(() => {
        label('connection', '离线数据');
      });
  }
})();
