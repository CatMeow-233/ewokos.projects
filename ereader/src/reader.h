#ifndef EREADER_READER_H
#define EREADER_READER_H

#include "common.h"
#include "book.h"
#include <font/font.h>
#include <Widget/Widget.h>

using namespace Ewok;

namespace er {

/* Immersive reading surface: single page in portrait, two-page spread
   in landscape, slide page-turn animation, tap zones, swipe, keyboard,
   draggable progress rail. In landscape the reader can also switch to a
   single page (2/3 of the width, centred) stacked in a continuous
   vertical column (no page turning, drag/wheel scrolling). Pages are
   rendered ahead of time by the Preloader worker; painting only blits
   cached bitmaps. */
class ReaderWidget : public Widget {
public:
	typedef void (*BackFunc)(void* arg);

private:
	Store* _store;
	Preloader* _pre;

	string _fname;
	string _title;
	bool _pdf;
	bool _open;            /* a book has been handed to the worker */
	int _pendingPage;      /* progress to apply once geometry exists */

	int _spread;
	bool _landscape;       /* content wide enough for a spread       */
	bool _two;             /* two-page spread mode                   */
	bool _scroll;          /* single page, continuous vertical scroll */
	int _pageW, _pageH;    /* render geometry of one page            */
	int _viewH;            /* scroll viewport height                 */
	int _totalH;           /* scroll column height (pages + gaps)    */
	int _scrollY;          /* viewport top inside the column         */
	int _topsCount;        /* page count _tops was built for         */
	vector<int> _tops;     /* page tops; _tops[n] = total + gap      */
	int _lastCount;
	uint64_t _lastGen;

	/* flash-free font-size swap: keep blitting the old epoch's pages
	   (held against eviction) completely unchanged until the new
	   epoch's spread is fully rendered, then swap in one full repaint */
	uint64_t _shownEpoch;  /* epoch of the pages currently drawn   */
	uint64_t _newEpoch;    /* epoch awaited (0 = idle)             */
	uint64_t _holdEpoch;   /* epoch the held pages belong to       */
	int _oldCount;         /* bar count frozen while waiting       */
	int _keepPage;         /* reading position to re-apply at swap */
	graph_t* _hold[2];     /* borrowed old pages, eviction-proof   */
	int _holdPage[2];

	bool _toolbar;

	/* slide animation */
	bool _anim;
	int _animFrom, _animDir, _animStep;

	/* pointer gesture state */
	bool _down, _moved, _seekDrag;
	int _downX, _downY, _lastY;

	/* hit rects (widget-local), rebuilt every paint */
	grect_t _backBtn, _smallBtn, _bigBtn, _themeBtn, _layoutBtn;
	grect_t _seekHit;
	int _seekX0, _seekX1, _seekY;

	int  maxSpread(int count) const;
	int  firstPage(int spread) const;
	int  spreadOf(int page) const;
	void spreadPages(int spread, int& left, int& right) const;
	int  curPercent(int count) const;
	void saveProgress();
	void applyGeometry(const grect_t& r);
	void requestPages();
	void requestScrollPages(uint32_t ink, uint64_t epoch);
	void buildTops();
	int  pageHOf(int idx) const;
	void visiblePages(int& first, int& last);
	int  scrollMax() const;
	int  scrollPage();
	void clampScroll();
	void scrollBy(int dy);
	void scrollToPage(int page);
	void toggleLayout();
	int  scrollStep() const;
	void rebuildBook();
	void releaseHolds();
	void startTransition(uint64_t newEpoch, int keepPage);
	void abortTransition(bool commit);
	bool spreadReady(uint64_t epoch, int count, int spread);
	void gotoSpread(int s, bool animate);
	void turn(int dir);
	void seekTo(int x);
	void changeFontSize(int delta);
	void cycleTheme();
	void drawPaper(graph_t* g, const Palette& p, int x, int y, int w, int h);
	void drawSlot(graph_t* g, font_t* font, const Palette& p, int page, int x, int y,
			int w, int h, uint64_t epoch);
	void drawSpread(graph_t* g, font_t* font, const Palette& p,
			const grect_t& content, int spread, int offsetX, uint64_t epoch);
	void drawColumn(graph_t* g, font_t* font, const Palette& p,
			const grect_t& content, uint64_t epoch);
	void drawBars(graph_t* g, XTheme* theme, const grect_t& r, const Palette& p);

protected:
	void onRepaint(graph_t* g, XTheme* theme, const grect_t& r);
	void onTimer(uint32_t timerFPS, uint32_t timerSteps);
	bool onMouse(xevent_t* ev);
	bool onIM(xevent_t* ev);

public:
	BackFunc backFunc;
	void* funcArg;

	ReaderWidget(Store* store, Preloader* pre);
	void openBook(const string& fname);
	void closeBook();
	bool isOpen() const { return _open; }
};

}

#endif