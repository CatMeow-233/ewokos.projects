#include "common.h"

#include "AnimBlendHierarchy.h"
#include "AnimBlendClumpData.h"
#include "RpAnimBlend.h"
#include "AnimManager.h"
#include "AnimBlendAssociation.h"
#include "MemoryMgr.h"

#ifdef RE3_HEAP_DIAG
#include <stdio.h>
extern "C" int ewok_ptr_in_heap(const void *p);
// Central registry: nodes/hierarchy are immutable after Init, so a shadow
// comparison catches corruption from ANY access path (update loop, CopyAnimation,
// UncompressAnimation, ...) within one sweep, not just the path that crashes.
struct Re3DiagAssoc {
	CAnimBlendAssociation *a;
	CAnimBlendNode *nodes;
	CAnimBlendHierarchy *hier;
	int numNodes;
};
static Re3DiagAssoc re3_diag_reg[4096];
static int re3_diag_reg_n = 0;
static int re3_diag_corruptions = 0;
static const void *re3_diag_reported[256];
static int re3_diag_reported_n = 0;

static int re3_diag_was_reported(const void *p) {
	for(int i = 0; i < re3_diag_reported_n; i++)
		if(re3_diag_reported[i] == p) return 1;
	return 0;
}
static void re3_diag_words(const char *tag, const void *p, int n) {
	if(!ewok_ptr_in_heap(p)) { printf("RE3DIAG %s %p NOT-IN-HEAP\n", tag, p); return; }
	const uintptr_t *w = (const uintptr_t*)p;
	printf("RE3DIAG %s %p:", tag, p);
	for(int i = 0; i < n; i++) printf(" %016llx", (unsigned long long)w[i]);
	printf("\n");
}
void re3_diag_register(CAnimBlendAssociation *a) {
	if(re3_diag_reg_n >= 4096) return;
	re3_diag_reg[re3_diag_reg_n].a = a;
	re3_diag_reg[re3_diag_reg_n].nodes = a->nodes;
	re3_diag_reg[re3_diag_reg_n].hier = a->hierarchy;
	re3_diag_reg[re3_diag_reg_n].numNodes = a->numNodes;
	re3_diag_reg_n++;
}
void re3_diag_unregister(CAnimBlendAssociation *a) {
	for(int i = 0; i < re3_diag_reg_n; i++) {
		if(re3_diag_reg[i].a == a) {
			re3_diag_reg[i] = re3_diag_reg[--re3_diag_reg_n];
			return;
		}
	}
}
static void re3_diag_dump_assoc(CAnimBlendAssociation *a, Re3DiagAssoc *s, const char *why) {
	if(re3_diag_was_reported(a)) return;
	re3_diag_reported[re3_diag_reported_n++ & 255] = a;
	re3_diag_corruptions++;
	printf("RE3DIAG CORRUPT #%d why=%s assoc=%p animId=%d flags=%x reg_n=%d\n",
	       re3_diag_corruptions, why, a, a->animId, a->flags, re3_diag_reg_n);
	printf("RE3DIAG   now nodes=%p hier=%p numNodes=%d | shadow nodes=%p hier=%p numNodes=%d\n",
	       a->nodes, a->hierarchy, a->numNodes, s->nodes, s->hier, s->numNodes);
	re3_diag_words("assoc-raw", a, 11);
	// trunk block header sits 32 bytes before the payload: next,prev,size|used,mem
	re3_diag_words("assoc-blkhdr", (const char*)a - 32, 4);
	if(ewok_ptr_in_heap((const char*)a - 32)) {
		const uintptr_t *hdr = (const uintptr_t*)((const char*)a - 32);
		const void *prev = (const void*)hdr[1];
		if(ewok_ptr_in_heap(prev)) {
			re3_diag_words("prev-blkhdr", prev, 4);
			// tail of previous block payload (the 32 bytes right before this header)
			re3_diag_words("prev-payload-tail", (const char*)a - 64, 4);
		}
	}
	if(a->nodes && ewok_ptr_in_heap(a->nodes))
		re3_diag_words("nodes0-raw", a->nodes, 6);
	fflush(stdout);
}
void re3_diag_sweep(void) {
	static int buf_set = 0;
	if(!buf_set) { setvbuf(stdout, NULL, _IOLBF, 0); buf_set = 1; }
	for(int i = 0; i < re3_diag_reg_n; i++) {
		Re3DiagAssoc *s = &re3_diag_reg[i];
		CAnimBlendAssociation *a = s->a;
		if(!ewok_ptr_in_heap(a)) { re3_diag_dump_assoc(a, s, "assoc-not-in-heap"); continue; }
		if(a->nodes != s->nodes) { re3_diag_dump_assoc(a, s, "nodes-changed"); continue; }
		if(a->hierarchy != s->hier) { re3_diag_dump_assoc(a, s, "hierarchy-changed"); continue; }
		if(a->numNodes != s->numNodes) { re3_diag_dump_assoc(a, s, "numNodes-changed"); continue; }
		if(a->nodes && !ewok_ptr_in_heap(a->nodes)) { re3_diag_dump_assoc(a, s, "nodes-not-in-heap"); continue; }
	}
}
#endif // RE3_HEAP_DIAG

CAnimBlendAssociation::CAnimBlendAssociation(void)
{
	nodes = nil;
	blendAmount = 1.0f;
	blendDelta = 0.0f;
	currentTime = 0.0f;
	speed = 1.0f;
	timeStep = 0.0f;
	animId = -1;
	flags = 0;
	callbackType = CB_NONE;
	link.Init();
}

CAnimBlendAssociation::CAnimBlendAssociation(CAnimBlendAssociation &other)
{
	nodes = nil;
	blendAmount = 1.0f;
	blendDelta = 0.0f;
	currentTime = 0.0f;
	speed = 1.0f;
	timeStep = 0.0f;
	callbackType = CB_NONE;
	link.Init();
	Init(other);
}

CAnimBlendAssociation::~CAnimBlendAssociation(void)
{
	FreeAnimBlendNodeArray();
	link.Remove();
}


void
CAnimBlendAssociation::AllocateAnimBlendNodeArray(int n)
{
	int i;

	nodes = (CAnimBlendNode*)RwMallocAlign(n*sizeof(CAnimBlendNode), 64);
	for(i = 0; i < n; i++)
		nodes[i].Init();
}

void
CAnimBlendAssociation::FreeAnimBlendNodeArray(void)
{
	assert(nodes != nil);
#ifdef RE3_HEAP_DIAG
	// Poison before release: a dangling assoc still referencing this array
	// will read 0xDD words, distinguishing use-after-free from overflow.
	memset(nodes, 0xDD, (size_t)numNodes * sizeof(CAnimBlendNode));
#endif
	RwFreeAlign(nodes);
}

void
CAnimBlendAssociation::Init(RpClump *clump, CAnimBlendHierarchy *hier)
{
	int i;
	AnimBlendFrameData *frame;

	CAnimBlendClumpData *clumpData = *RPANIMBLENDCLUMPDATA(clump);
	numNodes = clumpData->numFrames;
	AllocateAnimBlendNodeArray(numNodes);
	for(i = 0; i < numNodes; i++)
		nodes[i].association = this;
	hierarchy = hier;

	// Init every node from a sequence and a Clump frame
	// NB: This is where the order of nodes is defined
	for(i = 0; i < hier->numSequences; i++){
		CAnimBlendSequence *seq = &hier->sequences[i];
		frame = RpAnimBlendClumpFindFrame(clump, seq->name);
		if(frame && seq->numFrames > 0)
			nodes[frame - clumpData->frames].sequence = seq;
	}
}

void
CAnimBlendAssociation::Init(CAnimBlendAssociation &assoc)
{
	int i;

	hierarchy = assoc.hierarchy;
	numNodes = assoc.numNodes;
	flags = assoc.flags;
	animId = assoc.animId;
	AllocateAnimBlendNodeArray(numNodes);
	for(i = 0; i < numNodes; i++){
		nodes[i] = assoc.nodes[i];
		nodes[i].association = this;
	}
}

void
CAnimBlendAssociation::SetBlend(float amount, float delta)
{
	blendAmount = amount;
	blendDelta = delta;
}

void
CAnimBlendAssociation::SetFinishCallback(void (*cb)(CAnimBlendAssociation*, void*), void *arg)
{
	callbackType = CB_FINISH;
	callback = cb;
	callbackArg = arg;
}

void
CAnimBlendAssociation::SetDeleteCallback(void (*cb)(CAnimBlendAssociation*, void*), void *arg)
{
	callbackType = CB_DELETE;
	callback = cb;
	callbackArg = arg;
}

void
CAnimBlendAssociation::SetCurrentTime(float time)
{
	int i;

	for(currentTime = time; currentTime >= hierarchy->totalLength; currentTime -= hierarchy->totalLength)
		if(!IsRepeating())
			return;
	CAnimManager::UncompressAnimation(hierarchy);
	for(i = 0; i < numNodes; i++)
		if(nodes[i].sequence)
			nodes[i].FindKeyFrame(currentTime);
}

void
CAnimBlendAssociation::SyncAnimation(CAnimBlendAssociation *other)
{
	SetCurrentTime(other->currentTime/other->hierarchy->totalLength * hierarchy->totalLength);
}

void
CAnimBlendAssociation::Start(float time)
{
	flags |= ASSOC_RUNNING;
	SetCurrentTime(time);
}

bool
CAnimBlendAssociation::UpdateTime(float timeDelta, float relSpeed)
{
	if(!IsRunning())
		return true;

	timeStep = (flags & ASSOC_MOVEMENT ? relSpeed*hierarchy->totalLength : speed) * timeDelta;
	currentTime += timeStep;

	if(currentTime >= hierarchy->totalLength){
		// Ran past end

		if(IsRepeating())
			currentTime -= hierarchy->totalLength;
		else{
			currentTime = hierarchy->totalLength;
			flags &= ~ASSOC_RUNNING;
			if(flags & ASSOC_FADEOUTWHENDONE){
				flags |= ASSOC_DELETEFADEDOUT;
				blendDelta = -4.0f;
			}
			if(callbackType == CB_FINISH){
				callbackType = CB_NONE;
				callback(this, callbackArg);
			}
		}
	}
	return true;
}

// return whether we still exist after this function
bool
CAnimBlendAssociation::UpdateBlend(float timeDelta)
{
	blendAmount += blendDelta * timeDelta;

	if(blendAmount <= 0.0f && blendDelta < 0.0f){
		// We're faded out and are not fading in
		blendAmount = 0.0f;
		blendDelta = Max(0.0f, blendDelta);
		if(flags & ASSOC_DELETEFADEDOUT){
			if(callbackType == CB_FINISH || callbackType == CB_DELETE)
				callback(this, callbackArg);
			delete this;
			return false;
		}
	}

	if(blendAmount > 1.0f){
		// Maximally faded in, clamp values
		blendAmount = 1.0f;
		blendDelta = Min(0.0f, blendDelta);
	}

	return true;
}
