// Prepared with OpenAI tools, 2026-12-10; assistance disclosed in SOURCE_NOTES.md.
/** Reorder the verified English deck around graded evidence; preserve every slide. */
export const ORDER_V09=[1,2,3,4,5,6,7,14,20,11,10,13,8,9,12,15,16,17,18,19,21,22];
const exact=(s,name)=>{const a=s.shapes.items.filter(x=>x.name===name);if(a.length!==1)throw new Error(`Expected one ${name}`);return a[0];};
export function simplifyV09(p,content,evidence){
 if(p.slides.items.length!==22)throw new Error('Expected22 existing slides');
 const slides=[...p.slides.items],ids=slides.map(s=>s.id);
 if(String(exact(slides[7],'Title').text)!=='Two feedback channels can change the window effect')throw new Error('Expected original v0.8 slide order');
 if(content.slides.map(s=>s.old_source_number).join(',')!==ORDER_V09.join(','))throw new Error('Content order mismatch');
 exact(slides[4],'Source').text='H1/H2: paired t tests. H3: HC3 regression. Holm correction, α = 0.05. Independent pairs, not days';
 exact(slides[6],'Subtitle').text='H1 and H2: 500 independent window pairs at e = 1';
 const h2=evidence.legacy.primary_tests.rows.find(x=>x.id==='H2');
 if(!h2||h2.display_scale_from_raw!==100)throw new Error('Expected H2 in percentage points of initial notional per day');
 exact(slides[6],'H3 title').text='H2  Absolute change';
 exact(slides[6],'H3 estimate').text='+'+h2.estimate.toFixed(3);
 exact(slides[6],'H3 units').text='pp of initial notional/day\n95% CI ['+h2.ci95_bootstrap_t.map(x=>x.toFixed(3)).join(', ')+']';
 exact(slides[13],'Subtitle').text='Five option exposure levels, with 500 independent window pairs at each';
 exact(slides[9],'Subtitle').text='Compare each signal with a control history; keep the other signal unchanged';
 p.slides.reorder(ORDER_V09.map(n=>ids[n-1]));
 p.slides.items.forEach((s,i)=>{const a=s.shapes.items.filter(x=>x.name==='Page number');if(a.length===1)a[0].text=String(i+1).padStart(2,'0');else if(i>0&&ORDER_V09[i]!==13)throw new Error('Missing page number');});
 if(new Set(p.slides.items.map(s=>s.id)).size!==22||ids.some(id=>!p.slides.items.some(s=>s.id===id)))throw new Error('Slide identity was lost');
 return {slides:22,main:12,backup:10,seconds:600,allSlideIdsPreserved:true,oldToNew:ORDER_V09.map((old,i)=>({old,new:i+1})),h2AbsoluteEffect:h2.estimate,h2IndividualCI:h2.ci95_bootstrap_t};
}
