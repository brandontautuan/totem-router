const assert = require('node:assert/strict');
const {chromium} = require('playwright-core');

const defaultRoster = [
  {id: 'fr', name: 'French translator', capabilities: ['French translation']},
  {id: 'db', name: 'Database engineer', capabilities: ['SQL tuning']},
];
const offline = {...defaultRoster[0], runtime: {availability: 'unavailable'}};
const roles = [
  {id: 'eng', name: 'Engineer', capabilities: ['Python development']},
  {id: 'pm', name: 'Project manager', capabilities: ['Coordinating teams and release milestones']},
];

async function check() {
  const space = await fetch('https://huggingface.co/api/spaces/totemlayer/totem-router').then(r => r.json());
  assert.equal(space.runtime.stage, 'RUNNING');
  console.log('Testing', space.id, space.sha, space.host);
  const browser = await chromium.launch({
    executablePath: '/usr/bin/google-chrome', headless: true, args: ['--disable-webgpu'],
  });
  try {
    const page = await browser.newPage({viewport: {width: 1080, height: 950}});
    page.on('pageerror', e => console.log('Page error:', e.message));
    page.on('requestfailed', r => console.log('Failed request:', new URL(r.url()).pathname, r.failure().errorText));
    await page.goto(space.host + '/index.html');
    const cases = [
      ['Unavailable', 'Translate the paragraph into French.', [offline], 'specialist', 'No eligible match'],
      ['Duplicate ID', 'Translate the paragraph into French.', [defaultRoster[0], defaultRoster[0]], 'specialist', 'Candidate IDs must be unique.'],
      ['French translation', 'Translate the paragraph into French.', defaultRoster, 'specialist', 'fr'],
      ['Database optimization', 'Profile a slow PostgreSQL query and tune the SQL indexes.', defaultRoster, 'specialist', 'db'],
      ['Coordination', 'Coordinate release milestones across our teams.', roles, 'orchestrator', 'pm'],
      ['No applicable skill', 'Repair the leaking copper pipe under my kitchen sink.', defaultRoster, 'specialist', 'No eligible match'],
      ['Reordered roster', 'Rewrite our welcome letter in idiomatic French.', [...defaultRoster].reverse(), 'specialist', 'fr'],
      ['Three candidates', 'Draw an icon for a weather app.', [
        defaultRoster[1], {id: 'art', name: 'Illustrator', capabilities: ['Icon design', 'Vector illustration']}, defaultRoster[0],
      ], 'specialist', 'art'],
    ];
    const button = page.getByRole('button', {name: 'Route task'});
    const result = page.locator('output');
    const failures = [];
    for (const [name, task, roster, kind, expected] of cases) {
      await page.getByLabel('Task', {exact: true}).fill(task);
      await page.getByLabel('Role', {exact: true}).selectOption(kind);
      await page.getByLabel('Candidate roster (JSON)').fill(JSON.stringify(roster, null, 2));
      await button.click();
      const timer = setInterval(async () => {
        try { console.log(name + ': ' + await result.innerText()); } catch {}
      }, 25000);
      try {
        await page.waitForFunction(() => !document.querySelector('#submit').disabled, null, {timeout: 480000});
      } finally {
        clearInterval(timer);
      }
      const output = (await result.innerText()).trim();
      const choice = output.split('\n')[0].trim();
      console.log(name, '=>', output.replace(/\n/g, ' / '));
      if (choice !== expected) failures.push(name + ' expected ' + expected + ', got ' + output);
      if (name === 'French translation') await page.screenshot({path: '/tmp/totem-router-check.png'});
    }
    assert.deepEqual(failures, []);
  } finally {
    await browser.close();
  }
}
check().catch(e => {console.error(e); process.exitCode = 1;});
