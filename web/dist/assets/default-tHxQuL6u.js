var r=`(function() {
	// src/core/changes.ts
	/**
	* The changes one step makes to a text: replacements sorted by position,
	* never overlapping, every offset counted in the text before the step.
	*
	* A change set maps positions from the old text to the new one (cursors,
	* marks, diagnostics follow the edit), inverts (undo), and composes with the
	* one after it (merging steps).
	*/
	var ChangeSet = class ChangeSet {
		changes;
		length;
		/** Running length difference after each change, for mapping by binary search. */
		shifts;
		constructor(changes, length) {
			this.changes = changes;
			this.length = length;
		}
		/**
		* Changes to a text of \`length\`. Specs may come in any order; touching
		* ones are joined, overlapping ones are a mistake.
		*/
		static of(specs, length) {
			const sorted = (Array.isArray(specs) ? specs : [specs]).map((spec) => ({
				from: spec.from,
				to: spec.to ?? spec.from,
				insert: spec.insert ?? ""
			})).filter((change) => change.from !== change.to || change.insert).sort((a, b) => a.from - b.from || a.to - b.to);
			const changes = [];
			for (const change of sorted) {
				if (change.from < 0 || change.to > length || change.from > change.to) throw new RangeError(\`[@dou-ui/code] change \${change.from}–\${change.to} is outside 0–\${length}\`);
				const last = changes[changes.length - 1];
				if (last && change.from < last.to) throw new RangeError(\`[@dou-ui/code] changes \${last.from}–\${last.to} and \${change.from}–\${change.to} overlap\`);
				if (change.insert.includes("\\r")) change.insert = change.insert.replace(/\\r\\n?/g, "\\n");
				if (last && change.from === last.to) {
					last.to = change.to;
					last.insert += change.insert;
				} else changes.push(change);
			}
			return new ChangeSet(changes, length);
		}
		/** No changes at all. */
		static empty(length) {
			return new ChangeSet([], length);
		}
		get empty() {
			return this.changes.length === 0;
		}
		/** Length of the text after the changes. */
		get newLength() {
			let length = this.length;
			for (const change of this.changes) length += change.insert.length - (change.to - change.from);
			return length;
		}
		/** Applies the changes to \`text\`, which must be the text they were made for. */
		apply(text) {
			if (text.length !== this.length) throw new RangeError(\`[@dou-ui/code] changes for a text of \${this.length} applied to one of \${text.length}\`);
			for (let i = this.changes.length - 1; i >= 0; i--) {
				const change = this.changes[i];
				text = text.replace(change.from, change.to, change.insert);
			}
			return text;
		}
		/** The changes that undo these, given the text before them. */
		invert(text) {
			let shift = 0;
			const out = [];
			for (const change of this.changes) {
				const from = change.from + shift;
				out.push({
					from,
					to: from + change.insert.length,
					insert: text.slice(change.from, change.to)
				});
				shift += change.insert.length - (change.to - change.from);
			}
			return new ChangeSet(out, this.newLength);
		}
		/** Where \`pos\` in the old text is in the new one. */
		mapPos(pos, assoc = -1) {
			const changes = this.changes;
			if (!changes.length) return pos;
			if (!this.shifts) {
				let shift = 0;
				this.shifts = changes.map((change) => shift += change.insert.length - (change.to - change.from));
			}
			let lo = 0;
			let hi = changes.length - 1;
			let found = -1;
			while (lo <= hi) {
				const mid = lo + hi >> 1;
				if (changes[mid].from <= pos) {
					found = mid;
					lo = mid + 1;
				} else hi = mid - 1;
			}
			if (found < 0) return pos;
			const change = changes[found];
			const before = found ? this.shifts[found - 1] : 0;
			if (pos > change.to) return pos + this.shifts[found];
			const start = change.from + before;
			const end = start + change.insert.length;
			if (pos === change.from && change.from === change.to) return assoc < 0 ? start : end;
			if (pos === change.from) return start;
			if (pos === change.to) return end;
			return assoc < 0 ? start : end;
		}
		/** Whether any change touches \`from\`–\`to\` of the old text. */
		touches(from, to = from) {
			return this.changes.some((change) => change.from <= to && change.to >= from);
		}
		/** These changes followed by \`next\`, which was made for the text these produce. */
		compose(next) {
			if (next.length !== this.newLength) throw new RangeError(\`[@dou-ui/code] composing changes for \${next.length} after ones that make \${this.newLength}\`);
			const a = toOps(this);
			const b = toOps(next);
			const out = [];
			let i = 0;
			let j = 0;
			let opA = a[i++];
			let opB = b[j++];
			while (opA || opB) if (opA && "delete" in opA) {
				out.push(opA);
				opA = a[i++];
			} else if (opB && "insert" in opB) {
				out.push(opB);
				opB = b[j++];
			} else if (opA && opB) {
				const sizeA = "retain" in opA ? opA.retain : opA.insert.length;
				const sizeB = "retain" in opB ? opB.retain : opB.delete;
				const n = Math.min(sizeA, sizeB);
				if ("retain" in opA) out.push("retain" in opB ? { retain: n } : { delete: n });
				else if ("retain" in opB) out.push({ insert: opA.insert.slice(0, n) });
				opA = sizeA > n ? shrink(opA, n) : a[i++];
				opB = sizeB > n ? shrink(opB, n) : b[j++];
			} else throw new RangeError("[@dou-ui/code] change sets of different lengths");
			return fromOps(out, this.length);
		}
	};
	function shrink(op, n) {
		if ("retain" in op) return { retain: op.retain - n };
		if ("delete" in op) return { delete: op.delete - n };
		return { insert: op.insert.slice(n) };
	}
	function toOps(set) {
		const ops = [];
		let pos = 0;
		for (const change of set.changes) {
			if (change.from > pos) ops.push({ retain: change.from - pos });
			if (change.to > change.from) ops.push({ delete: change.to - change.from });
			if (change.insert) ops.push({ insert: change.insert });
			pos = change.to;
		}
		if (set.length > pos) ops.push({ retain: set.length - pos });
		return ops;
	}
	function fromOps(ops, length) {
		const specs = [];
		let pos = 0;
		let open = null;
		for (const op of ops) {
			if ("retain" in op) {
				if (!op.retain) continue;
				open = null;
				pos += op.retain;
				continue;
			}
			if (!open) {
				open = {
					from: pos,
					to: pos,
					insert: ""
				};
				specs.push(open);
			}
			if ("delete" in op) {
				open.to += op.delete;
				pos += op.delete;
			} else open.insert += op.insert;
		}
		return ChangeSet.of(specs, length);
	}
	// ../../node_modules/.bun/@vue+shared@3.5.44/node_modules/@vue/shared/dist/shared.esm-bundler.js
	/**
	* @vue/shared v3.5.44
	* (c) 2018-present Yuxi (Evan) You and Vue contributors
	* @license MIT
	**/
	// @__NO_SIDE_EFFECTS__
	function makeMap(str) {
		const map = /* @__PURE__ */ Object.create(null);
		for (const key of str.split(",")) map[key] = 1;
		return (val) => val in map;
	}
	const EMPTY_OBJ = !!(process.env.NODE_ENV !== "production") ? Object.freeze({}) : {};
	process.env.NODE_ENV !== "production" && Object.freeze([]);
	const NOOP = () => {};
	const isOn = (key) => key.charCodeAt(0) === 111 && key.charCodeAt(1) === 110 && (key.charCodeAt(2) > 122 || key.charCodeAt(2) < 97);
	const isModelListener = (key) => key.startsWith("onUpdate:");
	const extend = Object.assign;
	const hasOwnProperty$1 = Object.prototype.hasOwnProperty;
	const hasOwn = (val, key) => hasOwnProperty$1.call(val, key);
	const isArray = Array.isArray;
	const isMap = (val) => toTypeString(val) === "[object Map]";
	const isSet = (val) => toTypeString(val) === "[object Set]";
	const isFunction = (val) => typeof val === "function";
	const isString = (val) => typeof val === "string";
	const isSymbol = (val) => typeof val === "symbol";
	const isObject = (val) => val !== null && typeof val === "object";
	const isPromise = (val) => {
		return (isObject(val) || isFunction(val)) && isFunction(val.then) && isFunction(val.catch);
	};
	const objectToString = Object.prototype.toString;
	const toTypeString = (value) => objectToString.call(value);
	const toRawType = (value) => {
		return toTypeString(value).slice(8, -1);
	};
	const isPlainObject = (val) => toTypeString(val) === "[object Object]";
	const isIntegerKey = (key) => isString(key) && key !== "NaN" && key[0] !== "-" && "" + parseInt(key, 10) === key;
	const cacheStringFunction = (fn) => {
		const cache = /* @__PURE__ */ Object.create(null);
		return ((str) => {
			return cache[str] || (cache[str] = fn(str));
		});
	};
	const capitalize = cacheStringFunction((str) => {
		return str.charAt(0).toUpperCase() + str.slice(1);
	});
	const hasChanged = (value, oldValue) => !Object.is(value, oldValue);
	const def = (obj, key, value, writable = false) => {
		Object.defineProperty(obj, key, {
			configurable: true,
			enumerable: false,
			writable,
			value
		});
	};
	let _globalThis;
	const getGlobalThis = () => {
		return _globalThis || (_globalThis = typeof globalThis !== "undefined" ? globalThis : typeof self !== "undefined" ? self : typeof window !== "undefined" ? window : typeof global !== "undefined" ? global : {});
	};
	function normalizeStyle(value) {
		if (isArray(value)) {
			const res = {};
			for (let i = 0; i < value.length; i++) {
				const item = value[i];
				const normalized = isString(item) ? parseStringStyle(item) : normalizeStyle(item);
				if (normalized) for (const key in normalized) res[key] = normalized[key];
			}
			return res;
		} else if (isString(value) || isObject(value)) return value;
	}
	const listDelimiterRE = /;(?![^(]*\\))/g;
	const propertyDelimiterRE = /:([^]+)/;
	const styleCommentRE = /"(?:[^"\\\\]|\\\\[^])*"|'(?:[^'\\\\]|\\\\[^])*'|\\\\[^]|\\/\\*[^]*?\\*\\//g;
	function parseStringStyle(cssText) {
		const ret = {};
		cssText.replace(styleCommentRE, (match) => match.startsWith("/*") ? "" : match).split(listDelimiterRE).forEach((item) => {
			if (item) {
				const tmp = item.split(propertyDelimiterRE);
				tmp.length > 1 && (ret[tmp[0].trim()] = tmp[1].trim());
			}
		});
		return ret;
	}
	function normalizeClass(value) {
		let res = "";
		if (isString(value)) res = value;
		else if (isArray(value)) for (let i = 0; i < value.length; i++) {
			const normalized = normalizeClass(value[i]);
			if (normalized) res += normalized + " ";
		}
		else if (isObject(value)) {
			for (const name in value) if (value[name]) res += name + " ";
		}
		return res.trim();
	}
	// ../../node_modules/.bun/@vue+reactivity@3.5.44/node_modules/@vue/reactivity/dist/reactivity.esm-bundler.js
	/**
	* @vue/reactivity v3.5.44
	* (c) 2018-present Yuxi (Evan) You and Vue contributors
	* @license MIT
	**/
	function warn$2(msg, ...args) {
		console.warn(\`[Vue warn] \${msg}\`, ...args);
	}
	let activeSub;
	const pausedQueueEffects = /* @__PURE__ */ new WeakSet();
	var ReactiveEffect = class {
		constructor(fn) {
			this.fn = fn;
			/**
			* @internal
			*/
			this.deps = void 0;
			/**
			* @internal
			*/
			this.depsTail = void 0;
			/**
			* @internal
			*/
			this.flags = 5;
			/**
			* @internal
			*/
			this.next = void 0;
			/**
			* @internal
			*/
			this.cleanup = void 0;
			this.scheduler = void 0;
		}
		pause() {
			this.flags |= 64;
		}
		resume() {
			if (this.flags & 64) {
				this.flags &= -65;
				if (pausedQueueEffects.has(this)) {
					pausedQueueEffects.delete(this);
					this.trigger();
				}
			}
		}
		/**
		* @internal
		*/
		notify() {
			if (this.flags & 2 && !(this.flags & 32)) return;
			if (!(this.flags & 8)) batch(this);
		}
		run() {
			if (!(this.flags & 1)) return this.fn();
			this.flags |= 2;
			cleanupEffect(this);
			prepareDeps(this);
			const prevEffect = activeSub;
			const prevShouldTrack = shouldTrack;
			activeSub = this;
			shouldTrack = true;
			try {
				return this.fn();
			} finally {
				if (!!(process.env.NODE_ENV !== "production") && activeSub !== this) warn$2("Active effect was not restored correctly - this is likely a Vue internal bug.");
				cleanupDeps(this);
				activeSub = prevEffect;
				shouldTrack = prevShouldTrack;
				this.flags &= -3;
			}
		}
		stop() {
			if (this.flags & 1) {
				for (let link = this.deps; link; link = link.nextDep) removeSub(link);
				this.deps = this.depsTail = void 0;
				cleanupEffect(this);
				this.onStop && this.onStop();
				this.flags &= -2;
			}
		}
		trigger() {
			if (this.flags & 64) pausedQueueEffects.add(this);
			else if (this.scheduler) this.scheduler();
			else this.runIfDirty();
		}
		/**
		* @internal
		*/
		runIfDirty() {
			if (isDirty(this)) this.run();
		}
		get dirty() {
			return isDirty(this);
		}
	};
	let batchDepth = 0;
	let batchedSub;
	let batchedComputed;
	function batch(sub, isComputed = false) {
		sub.flags |= 8;
		if (isComputed) {
			sub.next = batchedComputed;
			batchedComputed = sub;
			return;
		}
		sub.next = batchedSub;
		batchedSub = sub;
	}
	function startBatch() {
		batchDepth++;
	}
	function endBatch() {
		if (--batchDepth > 0) return;
		if (batchedComputed) {
			let e = batchedComputed;
			batchedComputed = void 0;
			while (e) {
				const next = e.next;
				e.next = void 0;
				e.flags &= -9;
				e = next;
			}
		}
		let error;
		while (batchedSub) {
			let e = batchedSub;
			batchedSub = void 0;
			while (e) {
				const next = e.next;
				e.next = void 0;
				e.flags &= -9;
				if (e.flags & 1) try {
					e.trigger();
				} catch (err) {
					if (!error) error = err;
				}
				e = next;
			}
		}
		if (error) throw error;
	}
	function prepareDeps(sub) {
		for (let link = sub.deps; link; link = link.nextDep) {
			link.version = -1;
			link.prevActiveLink = link.dep.activeLink;
			link.dep.activeLink = link;
		}
	}
	function cleanupDeps(sub) {
		let head;
		let tail = sub.depsTail;
		let link = tail;
		while (link) {
			const prev = link.prevDep;
			if (link.version === -1) {
				if (link === tail) tail = prev;
				removeSub(link);
				removeDep(link);
			} else head = link;
			link.dep.activeLink = link.prevActiveLink;
			link.prevActiveLink = void 0;
			link = prev;
		}
		sub.deps = head;
		sub.depsTail = tail;
	}
	function isDirty(sub) {
		for (let link = sub.deps; link; link = link.nextDep) if (link.dep.version !== link.version || link.dep.computed && (refreshComputed(link.dep.computed) || link.dep.version !== link.version)) return true;
		if (sub._dirty) return true;
		return false;
	}
	function refreshComputed(computed) {
		if (computed.flags & 4 && !(computed.flags & 16)) return;
		computed.flags &= -17;
		if (computed.globalVersion === globalVersion) return;
		computed.globalVersion = globalVersion;
		if (!computed.isSSR && computed.flags & 128 && (!computed.deps && !computed._dirty || !isDirty(computed))) return;
		computed.flags |= 2;
		const dep = computed.dep;
		const prevSub = activeSub;
		const prevShouldTrack = shouldTrack;
		activeSub = computed;
		shouldTrack = true;
		try {
			prepareDeps(computed);
			const value = computed.fn(computed._value);
			if (dep.version === 0 || hasChanged(value, computed._value)) {
				computed.flags |= 128;
				computed._value = value;
				dep.version++;
			}
		} catch (err) {
			dep.version++;
			throw err;
		} finally {
			activeSub = prevSub;
			shouldTrack = prevShouldTrack;
			cleanupDeps(computed);
			computed.flags &= -3;
		}
	}
	function removeSub(link, soft = false) {
		const { dep, prevSub, nextSub } = link;
		if (prevSub) {
			prevSub.nextSub = nextSub;
			link.prevSub = void 0;
		}
		if (nextSub) {
			nextSub.prevSub = prevSub;
			link.nextSub = void 0;
		}
		if (!!(process.env.NODE_ENV !== "production") && dep.subsHead === link) dep.subsHead = nextSub;
		if (dep.subs === link) {
			dep.subs = prevSub;
			if (!prevSub && dep.computed) {
				dep.computed.flags &= -5;
				for (let l = dep.computed.deps; l; l = l.nextDep) removeSub(l, true);
			}
		}
		if (!soft && !--dep.sc && dep.map) dep.map.delete(dep.key);
	}
	function removeDep(link) {
		const { prevDep, nextDep } = link;
		if (prevDep) {
			prevDep.nextDep = nextDep;
			link.prevDep = void 0;
		}
		if (nextDep) {
			nextDep.prevDep = prevDep;
			link.nextDep = void 0;
		}
	}
	let shouldTrack = true;
	const trackStack = [];
	function pauseTracking() {
		trackStack.push(shouldTrack);
		shouldTrack = false;
	}
	function resetTracking() {
		const last = trackStack.pop();
		shouldTrack = last === void 0 ? true : last;
	}
	function cleanupEffect(e) {
		const { cleanup } = e;
		e.cleanup = void 0;
		if (cleanup) {
			const prevSub = activeSub;
			activeSub = void 0;
			try {
				cleanup();
			} finally {
				activeSub = prevSub;
			}
		}
	}
	let globalVersion = 0;
	var Link = class {
		constructor(sub, dep) {
			this.sub = sub;
			this.dep = dep;
			this.version = dep.version;
			this.nextDep = this.prevDep = this.nextSub = this.prevSub = this.prevActiveLink = void 0;
		}
	};
	var Dep = class {
		constructor(computed) {
			this.computed = computed;
			this.version = 0;
			/**
			* Link between this dep and the current active effect
			*/
			this.activeLink = void 0;
			/**
			* Doubly linked list representing the subscribing effects (tail)
			*/
			this.subs = void 0;
			/**
			* For object property deps cleanup
			*/
			this.map = void 0;
			this.key = void 0;
			/**
			* Subscriber counter
			*/
			this.sc = 0;
			/**
			* @internal
			*/
			this.__v_skip = true;
			if (!!(process.env.NODE_ENV !== "production")) this.subsHead = void 0;
		}
		track(debugInfo) {
			if (!activeSub || !shouldTrack || activeSub === this.computed) return;
			let link = this.activeLink;
			if (link === void 0 || link.sub !== activeSub) {
				link = this.activeLink = new Link(activeSub, this);
				if (!activeSub.deps) activeSub.deps = activeSub.depsTail = link;
				else {
					link.prevDep = activeSub.depsTail;
					activeSub.depsTail.nextDep = link;
					activeSub.depsTail = link;
				}
				addSub(link);
			} else if (link.version === -1) {
				link.version = this.version;
				if (link.nextDep) {
					const next = link.nextDep;
					next.prevDep = link.prevDep;
					if (link.prevDep) link.prevDep.nextDep = next;
					link.prevDep = activeSub.depsTail;
					link.nextDep = void 0;
					activeSub.depsTail.nextDep = link;
					activeSub.depsTail = link;
					if (activeSub.deps === link) activeSub.deps = next;
				}
			}
			if (!!(process.env.NODE_ENV !== "production") && activeSub.onTrack) activeSub.onTrack(extend({ effect: activeSub }, debugInfo));
			return link;
		}
		trigger(debugInfo) {
			this.version++;
			globalVersion++;
			this.notify(debugInfo);
		}
		notify(debugInfo) {
			startBatch();
			try {
				if (!!(process.env.NODE_ENV !== "production")) {
					for (let head = this.subsHead; head; head = head.nextSub) if (head.sub.onTrigger && !(head.sub.flags & 8)) head.sub.onTrigger(extend({ effect: head.sub }, debugInfo));
				}
				for (let link = this.subs; link; link = link.prevSub) if (link.sub.notify()) link.sub.dep.notify();
			} finally {
				endBatch();
			}
		}
	};
	function addSub(link) {
		link.dep.sc++;
		if (link.sub.flags & 4) {
			const computed = link.dep.computed;
			if (computed && !link.dep.subs) {
				computed.flags |= 20;
				for (let l = computed.deps; l; l = l.nextDep) addSub(l);
			}
			const currentTail = link.dep.subs;
			if (currentTail !== link) {
				link.prevSub = currentTail;
				if (currentTail) currentTail.nextSub = link;
			}
			if (!!(process.env.NODE_ENV !== "production") && link.dep.subsHead === void 0) link.dep.subsHead = link;
			link.dep.subs = link;
		}
	}
	const targetMap = /* @__PURE__ */ new WeakMap();
	const ITERATE_KEY = /* @__PURE__ */ Symbol(!!(process.env.NODE_ENV !== "production") ? "Object iterate" : "");
	const MAP_KEY_ITERATE_KEY = /* @__PURE__ */ Symbol(!!(process.env.NODE_ENV !== "production") ? "Map keys iterate" : "");
	const ARRAY_ITERATE_KEY = /* @__PURE__ */ Symbol(!!(process.env.NODE_ENV !== "production") ? "Array iterate" : "");
	function track(target, type, key) {
		if (shouldTrack && activeSub) {
			let depsMap = targetMap.get(target);
			if (!depsMap) targetMap.set(target, depsMap = /* @__PURE__ */ new Map());
			let dep = depsMap.get(key);
			if (!dep) {
				depsMap.set(key, dep = new Dep());
				dep.map = depsMap;
				dep.key = key;
			}
			if (!!(process.env.NODE_ENV !== "production")) dep.track({
				target,
				type,
				key
			});
			else dep.track();
		}
	}
	function trigger(target, type, key, newValue, oldValue, oldTarget) {
		const depsMap = targetMap.get(target);
		if (!depsMap) {
			globalVersion++;
			return;
		}
		const run = (dep) => {
			if (dep) {
				if (!!(process.env.NODE_ENV !== "production")) dep.trigger({
					target,
					type,
					key,
					newValue,
					oldValue,
					oldTarget
				});
				else dep.trigger();
			}
		};
		startBatch();
		if (type === "clear") depsMap.forEach(run);
		else {
			const targetIsArray = isArray(target);
			const isArrayIndex = targetIsArray && isIntegerKey(key);
			if (targetIsArray && key === "length") {
				const newLength = Number(newValue);
				depsMap.forEach((dep, key2) => {
					if (key2 === "length" || key2 === ARRAY_ITERATE_KEY || !isSymbol(key2) && key2 >= newLength) run(dep);
				});
			} else {
				if (key !== void 0 || depsMap.has(void 0)) run(depsMap.get(key));
				if (isArrayIndex) run(depsMap.get(ARRAY_ITERATE_KEY));
				switch (type) {
					case "add":
						if (!targetIsArray) {
							run(depsMap.get(ITERATE_KEY));
							if (isMap(target)) run(depsMap.get(MAP_KEY_ITERATE_KEY));
						} else if (isArrayIndex) run(depsMap.get("length"));
						break;
					case "delete":
						if (!targetIsArray) {
							run(depsMap.get(ITERATE_KEY));
							if (isMap(target)) run(depsMap.get(MAP_KEY_ITERATE_KEY));
						}
						break;
					case "set": if (isMap(target)) run(depsMap.get(ITERATE_KEY));
				}
			}
		}
		endBatch();
	}
	function reactiveReadArray(array) {
		const raw = /* @__PURE__ */ toRaw(array);
		if (raw === array) return raw;
		track(raw, "iterate", ARRAY_ITERATE_KEY);
		if (/* @__PURE__ */ isShallow(array)) return raw;
		if (!/* @__PURE__ */ isReadonly(array)) return raw.map(toReactive);
		return /* @__PURE__ */ isReactive(array) ? raw.map((item) => toReadonly(toReactive(item))) : raw.map(toReadonly);
	}
	function shallowReadArray(arr) {
		track(arr = /* @__PURE__ */ toRaw(arr), "iterate", ARRAY_ITERATE_KEY);
		return arr;
	}
	function toWrapped(target, item) {
		if (/* @__PURE__ */ isReadonly(target)) return /* @__PURE__ */ isReactive(target) ? toReadonly(toReactive(item)) : toReadonly(item);
		return toReactive(item);
	}
	const arrayInstrumentations = {
		__proto__: null,
		[Symbol.iterator]() {
			return iterator(this, Symbol.iterator, (item) => toWrapped(this, item));
		},
		concat(...args) {
			return reactiveReadArray(this).concat(...args.map((x) => isArray(x) ? reactiveReadArray(x) : x));
		},
		entries() {
			return iterator(this, "entries", (value) => {
				value[1] = toWrapped(this, value[1]);
				return value;
			});
		},
		every(fn, thisArg) {
			return apply(this, "every", fn, thisArg, void 0, arguments);
		},
		filter(fn, thisArg) {
			return apply(this, "filter", fn, thisArg, (v) => v.map((item) => toWrapped(this, item)), arguments);
		},
		find(fn, thisArg) {
			return apply(this, "find", fn, thisArg, (item) => toWrapped(this, item), arguments);
		},
		findIndex(fn, thisArg) {
			return apply(this, "findIndex", fn, thisArg, void 0, arguments);
		},
		findLast(fn, thisArg) {
			return apply(this, "findLast", fn, thisArg, (item) => toWrapped(this, item), arguments);
		},
		findLastIndex(fn, thisArg) {
			return apply(this, "findLastIndex", fn, thisArg, void 0, arguments);
		},
		forEach(fn, thisArg) {
			return apply(this, "forEach", fn, thisArg, void 0, arguments);
		},
		includes(...args) {
			return searchProxy(this, "includes", args);
		},
		indexOf(...args) {
			return searchProxy(this, "indexOf", args);
		},
		join(separator) {
			return reactiveReadArray(this).join(separator);
		},
		lastIndexOf(...args) {
			return searchProxy(this, "lastIndexOf", args);
		},
		map(fn, thisArg) {
			return apply(this, "map", fn, thisArg, void 0, arguments);
		},
		pop() {
			return noTracking(this, "pop");
		},
		push(...args) {
			return noTracking(this, "push", args);
		},
		reduce(fn, ...args) {
			return reduce(this, "reduce", fn, args);
		},
		reduceRight(fn, ...args) {
			return reduce(this, "reduceRight", fn, args);
		},
		shift() {
			return noTracking(this, "shift");
		},
		some(fn, thisArg) {
			return apply(this, "some", fn, thisArg, void 0, arguments);
		},
		splice(...args) {
			return noTracking(this, "splice", args);
		},
		toReversed() {
			return reactiveReadArray(this).toReversed();
		},
		toSorted(comparer) {
			return reactiveReadArray(this).toSorted(comparer);
		},
		toSpliced(...args) {
			return reactiveReadArray(this).toSpliced(...args);
		},
		unshift(...args) {
			return noTracking(this, "unshift", args);
		},
		values() {
			return iterator(this, "values", (item) => toWrapped(this, item));
		}
	};
	function iterator(self, method, wrapValue) {
		const arr = shallowReadArray(self);
		const methodFn = arr[method];
		const iter = methodFn.call(arr);
		if (arr !== self && !/* @__PURE__ */ isShallow(self)) {
			if (iter[Symbol.toStringTag] === "Array Iterator") {
				const wrapped = Object.create(Object.getPrototypeOf(iter));
				wrapped.next = () => wrapResult(iter.next(), wrapValue);
				if (methodFn !== arrayProto[method]) Object.defineProperties(wrapped, {
					return: { get() {
						const fn = iter.return;
						return typeof fn === "function" ? fn.bind(iter) : fn;
					} },
					throw: { get() {
						const fn = iter.throw;
						return typeof fn === "function" ? fn.bind(iter) : fn;
					} }
				});
				return wrapped;
			}
			iter._next = iter.next;
			iter.next = () => wrapResult(iter._next(), wrapValue);
		}
		return iter;
	}
	function wrapResult(result, wrapValue) {
		if (!result.done) result.value = wrapValue(result.value);
		return result;
	}
	const arrayProto = Array.prototype;
	function apply(self, method, fn, thisArg, wrappedRetFn, args) {
		const arr = shallowReadArray(self);
		const needsWrap = arr !== self && !/* @__PURE__ */ isShallow(self);
		const methodFn = arr[method];
		if (methodFn !== arrayProto[method]) {
			const result2 = methodFn.apply(self, args);
			return needsWrap ? toReactive(result2) : result2;
		}
		let wrappedFn = fn;
		if (arr !== self) {
			if (needsWrap) wrappedFn = function(item, index) {
				return fn.call(this, toWrapped(self, item), index, self);
			};
			else if (fn.length > 2) wrappedFn = function(item, index) {
				return fn.call(this, item, index, self);
			};
		}
		const result = methodFn.call(arr, wrappedFn, thisArg);
		return needsWrap && wrappedRetFn ? wrappedRetFn(result) : result;
	}
	function reduce(self, method, fn, args) {
		const arr = shallowReadArray(self);
		const needsWrap = arr !== self && !/* @__PURE__ */ isShallow(self);
		let wrappedFn = fn;
		let wrapInitialAccumulator = false;
		if (arr !== self) {
			if (needsWrap) {
				wrapInitialAccumulator = args.length === 0;
				wrappedFn = function(acc, item, index) {
					if (wrapInitialAccumulator) {
						wrapInitialAccumulator = false;
						acc = toWrapped(self, acc);
					}
					return fn.call(this, acc, toWrapped(self, item), index, self);
				};
			} else if (fn.length > 3) wrappedFn = function(acc, item, index) {
				return fn.call(this, acc, item, index, self);
			};
		}
		const result = arr[method](wrappedFn, ...args);
		return wrapInitialAccumulator ? toWrapped(self, result) : result;
	}
	function searchProxy(self, method, args) {
		const arr = /* @__PURE__ */ toRaw(self);
		track(arr, "iterate", ARRAY_ITERATE_KEY);
		const res = arr[method](...args);
		if ((res === -1 || res === false) && /* @__PURE__ */ isProxy(args[0])) {
			args[0] = /* @__PURE__ */ toRaw(args[0]);
			return arr[method](...args);
		}
		return res;
	}
	function noTracking(self, method, args = []) {
		pauseTracking();
		startBatch();
		const res = (/* @__PURE__ */ toRaw(self))[method].apply(self, args);
		endBatch();
		resetTracking();
		return res;
	}
	const isNonTrackableKeys = /* @__PURE__ */ makeMap(\`__proto__,__v_isRef,__isVue\`);
	const builtInSymbols = new Set(/* @__PURE__ */ Object.getOwnPropertyNames(Symbol).filter((key) => key !== "arguments" && key !== "caller").map((key) => Symbol[key]).filter(isSymbol));
	function hasOwnProperty(key) {
		if (!isSymbol(key)) key = String(key);
		const obj = /* @__PURE__ */ toRaw(this);
		track(obj, "has", key);
		return obj.hasOwnProperty(key);
	}
	var BaseReactiveHandler = class {
		constructor(_isReadonly = false, _isShallow = false) {
			this._isReadonly = _isReadonly;
			this._isShallow = _isShallow;
		}
		get(target, key, receiver) {
			if (key === "__v_skip") return target["__v_skip"];
			const isReadonly2 = this._isReadonly, isShallow2 = this._isShallow;
			if (key === "__v_isReactive") return !isReadonly2;
			else if (key === "__v_isReadonly") return isReadonly2;
			else if (key === "__v_isShallow") return isShallow2;
			else if (key === "__v_raw") {
				if (receiver === (isReadonly2 ? isShallow2 ? shallowReadonlyMap : readonlyMap : isShallow2 ? shallowReactiveMap : reactiveMap).get(target) || Object.getPrototypeOf(target) === Object.getPrototypeOf(receiver)) return target;
				return;
			}
			const targetIsArray = isArray(target);
			if (!isReadonly2) {
				let fn;
				if (targetIsArray && (fn = arrayInstrumentations[key])) return fn;
				if (key === "hasOwnProperty") return hasOwnProperty;
			}
			const res = Reflect.get(target, key, /* @__PURE__ */ isRef(target) ? target : receiver);
			if (isSymbol(key) ? builtInSymbols.has(key) : isNonTrackableKeys(key)) return res;
			if (!isReadonly2) track(target, "get", key);
			if (isShallow2) return res;
			if (/* @__PURE__ */ isRef(res)) {
				const value = targetIsArray && isIntegerKey(key) ? res : res.value;
				return isReadonly2 && isObject(value) ? /* @__PURE__ */ readonly(value) : value;
			}
			if (isObject(res)) return isReadonly2 ? /* @__PURE__ */ readonly(res) : /* @__PURE__ */ reactive(res);
			return res;
		}
	};
	var MutableReactiveHandler = class extends BaseReactiveHandler {
		constructor(isShallow2 = false) {
			super(false, isShallow2);
		}
		set(target, key, value, receiver) {
			let oldValue = target[key];
			const isArrayWithIntegerKey = isArray(target) && isIntegerKey(key);
			if (!this._isShallow) {
				const isOldValueReadonly = /* @__PURE__ */ isReadonly(oldValue);
				if (!/* @__PURE__ */ isShallow(value) && !/* @__PURE__ */ isReadonly(value)) {
					oldValue = /* @__PURE__ */ toRaw(oldValue);
					value = /* @__PURE__ */ toRaw(value);
				}
				if (!isArrayWithIntegerKey && /* @__PURE__ */ isRef(oldValue) && !/* @__PURE__ */ isRef(value)) {
					if (isOldValueReadonly) {
						if (!!(process.env.NODE_ENV !== "production")) warn$2(\`Set operation on key "\${String(key)}" failed: target is readonly.\`, target[key]);
						return true;
					} else {
						oldValue.value = value;
						return true;
					}
				}
			}
			const hadKey = isArrayWithIntegerKey ? Number(key) < target.length : hasOwn(target, key);
			const result = Reflect.set(target, key, value, /* @__PURE__ */ isRef(target) ? target : receiver);
			if (target === /* @__PURE__ */ toRaw(receiver) && result) {
				if (!hadKey) trigger(target, "add", key, value);
				else if (hasChanged(value, oldValue)) trigger(target, "set", key, value, oldValue);
			}
			return result;
		}
		deleteProperty(target, key) {
			const hadKey = hasOwn(target, key);
			const oldValue = target[key];
			const result = Reflect.deleteProperty(target, key);
			if (result && hadKey) trigger(target, "delete", key, void 0, oldValue);
			return result;
		}
		has(target, key) {
			const result = Reflect.has(target, key);
			if (!isSymbol(key) || !builtInSymbols.has(key)) track(target, "has", key);
			return result;
		}
		ownKeys(target) {
			track(target, "iterate", isArray(target) ? "length" : ITERATE_KEY);
			return Reflect.ownKeys(target);
		}
	};
	var ReadonlyReactiveHandler = class extends BaseReactiveHandler {
		constructor(isShallow2 = false) {
			super(true, isShallow2);
		}
		set(target, key) {
			if (!!(process.env.NODE_ENV !== "production")) warn$2(\`Set operation on key "\${String(key)}" failed: target is readonly.\`, target);
			return true;
		}
		deleteProperty(target, key) {
			if (!!(process.env.NODE_ENV !== "production")) warn$2(\`Delete operation on key "\${String(key)}" failed: target is readonly.\`, target);
			return true;
		}
	};
	const mutableHandlers = /* @__PURE__ */ new MutableReactiveHandler();
	const readonlyHandlers = /* @__PURE__ */ new ReadonlyReactiveHandler();
	const shallowReadonlyHandlers = /* @__PURE__ */ new ReadonlyReactiveHandler(true);
	const toShallow = (value) => value;
	const getProto = (v) => Reflect.getPrototypeOf(v);
	function createIterableMethod(method, isReadonly2, isShallow2) {
		return function(...args) {
			const target = this["__v_raw"];
			const rawTarget = /* @__PURE__ */ toRaw(target);
			const targetIsMap = isMap(rawTarget);
			const isPair = method === "entries" || method === Symbol.iterator && targetIsMap;
			const isKeyOnly = method === "keys" && targetIsMap;
			const innerIterator = target[method](...args);
			const wrap = isShallow2 ? toShallow : isReadonly2 ? toReadonly : toReactive;
			!isReadonly2 && track(rawTarget, "iterate", isKeyOnly ? MAP_KEY_ITERATE_KEY : ITERATE_KEY);
			return extend(Object.create(innerIterator), { next() {
				const { value, done } = innerIterator.next();
				return done ? {
					value,
					done
				} : {
					value: isPair ? [wrap(value[0]), wrap(value[1])] : wrap(value),
					done
				};
			} });
		};
	}
	function createReadonlyMethod(type) {
		return function(...args) {
			if (!!(process.env.NODE_ENV !== "production")) {
				const key = args[0] ? \`on key "\${args[0]}" \` : \`\`;
				warn$2(\`\${capitalize(type)} operation \${key}failed: target is readonly.\`, /* @__PURE__ */ toRaw(this));
			}
			return type === "delete" ? false : type === "clear" ? void 0 : this;
		};
	}
	function createInstrumentations(readonly, shallow) {
		const instrumentations = {
			get(key) {
				const target = this["__v_raw"];
				const rawTarget = /* @__PURE__ */ toRaw(target);
				const rawKey = /* @__PURE__ */ toRaw(key);
				if (!readonly) {
					if (hasChanged(key, rawKey)) track(rawTarget, "get", key);
					track(rawTarget, "get", rawKey);
				}
				const { has } = getProto(rawTarget);
				const wrap = shallow ? toShallow : readonly ? toReadonly : toReactive;
				if (has.call(rawTarget, key)) return wrap(target.get(key));
				else if (has.call(rawTarget, rawKey)) return wrap(target.get(rawKey));
				else if (target !== rawTarget) target.get(key);
			},
			get size() {
				const target = this["__v_raw"];
				!readonly && track(/* @__PURE__ */ toRaw(target), "iterate", ITERATE_KEY);
				return target.size;
			},
			has(key) {
				const target = this["__v_raw"];
				const rawTarget = /* @__PURE__ */ toRaw(target);
				const rawKey = /* @__PURE__ */ toRaw(key);
				if (!readonly) {
					if (hasChanged(key, rawKey)) track(rawTarget, "has", key);
					track(rawTarget, "has", rawKey);
				}
				return key === rawKey ? target.has(key) : target.has(key) || target.has(rawKey);
			},
			forEach(callback, thisArg) {
				const observed = this;
				const target = observed["__v_raw"];
				const rawTarget = /* @__PURE__ */ toRaw(target);
				const wrap = shallow ? toShallow : readonly ? toReadonly : toReactive;
				!readonly && track(rawTarget, "iterate", ITERATE_KEY);
				return target.forEach((value, key) => {
					return callback.call(thisArg, wrap(value), wrap(key), observed);
				});
			}
		};
		extend(instrumentations, readonly ? {
			add: createReadonlyMethod("add"),
			set: createReadonlyMethod("set"),
			delete: createReadonlyMethod("delete"),
			clear: createReadonlyMethod("clear")
		} : {
			add(value) {
				const target = /* @__PURE__ */ toRaw(this);
				const proto = getProto(target);
				const rawValue = /* @__PURE__ */ toRaw(value);
				const valueToAdd = !shallow && !/* @__PURE__ */ isShallow(value) && !/* @__PURE__ */ isReadonly(value) ? rawValue : value;
				if (!(proto.has.call(target, valueToAdd) || hasChanged(value, valueToAdd) && proto.has.call(target, value) || hasChanged(rawValue, valueToAdd) && proto.has.call(target, rawValue))) {
					target.add(valueToAdd);
					trigger(target, "add", valueToAdd, valueToAdd);
				}
				return this;
			},
			set(key, value) {
				if (!shallow && !/* @__PURE__ */ isShallow(value) && !/* @__PURE__ */ isReadonly(value)) value = /* @__PURE__ */ toRaw(value);
				const target = /* @__PURE__ */ toRaw(this);
				const { has, get } = getProto(target);
				let hadKey = has.call(target, key);
				if (!hadKey) {
					key = /* @__PURE__ */ toRaw(key);
					hadKey = has.call(target, key);
				} else if (!!(process.env.NODE_ENV !== "production")) checkIdentityKeys(target, has, key);
				const oldValue = get.call(target, key);
				target.set(key, value);
				if (!hadKey) trigger(target, "add", key, value);
				else if (hasChanged(value, oldValue)) trigger(target, "set", key, value, oldValue);
				return this;
			},
			delete(key) {
				const target = /* @__PURE__ */ toRaw(this);
				const { has, get } = getProto(target);
				let hadKey = has.call(target, key);
				if (!hadKey) {
					key = /* @__PURE__ */ toRaw(key);
					hadKey = has.call(target, key);
				} else if (!!(process.env.NODE_ENV !== "production")) checkIdentityKeys(target, has, key);
				const oldValue = get ? get.call(target, key) : void 0;
				const result = target.delete(key);
				if (hadKey) trigger(target, "delete", key, void 0, oldValue);
				return result;
			},
			clear() {
				const target = /* @__PURE__ */ toRaw(this);
				const hadItems = target.size !== 0;
				const oldTarget = !!(process.env.NODE_ENV !== "production") ? isMap(target) ? new Map(target) : new Set(target) : void 0;
				const result = target.clear();
				if (hadItems) trigger(target, "clear", void 0, void 0, oldTarget);
				return result;
			}
		});
		[
			"keys",
			"values",
			"entries",
			Symbol.iterator
		].forEach((method) => {
			instrumentations[method] = createIterableMethod(method, readonly, shallow);
		});
		return instrumentations;
	}
	function createInstrumentationGetter(isReadonly2, shallow) {
		const instrumentations = createInstrumentations(isReadonly2, shallow);
		return (target, key, receiver) => {
			if (key === "__v_isReactive") return !isReadonly2;
			else if (key === "__v_isReadonly") return isReadonly2;
			else if (key === "__v_isShallow") return shallow;
			else if (key === "__v_raw") return target;
			return Reflect.get(hasOwn(instrumentations, key) && key in target ? instrumentations : target, key, receiver);
		};
	}
	const mutableCollectionHandlers = { get: /* @__PURE__ */ createInstrumentationGetter(false, false) };
	const readonlyCollectionHandlers = { get: /* @__PURE__ */ createInstrumentationGetter(true, false) };
	const shallowReadonlyCollectionHandlers = { get: /* @__PURE__ */ createInstrumentationGetter(true, true) };
	function checkIdentityKeys(target, has, key) {
		const rawKey = /* @__PURE__ */ toRaw(key);
		if (rawKey !== key && has.call(target, rawKey)) {
			const type = toRawType(target);
			warn$2(\`Reactive \${type} contains both the raw and reactive versions of the same object\${type === \`Map\` ? \` as keys\` : \`\`}, which can lead to inconsistencies. Avoid differentiating between the raw and reactive versions of an object and only use the reactive version if possible.\`);
		}
	}
	const reactiveMap = /* @__PURE__ */ new WeakMap();
	const shallowReactiveMap = /* @__PURE__ */ new WeakMap();
	const readonlyMap = /* @__PURE__ */ new WeakMap();
	const shallowReadonlyMap = /* @__PURE__ */ new WeakMap();
	function targetTypeMap(rawType) {
		switch (rawType) {
			case "Object":
			case "Array": return 1;
			case "Map":
			case "Set":
			case "WeakMap":
			case "WeakSet": return 2;
			default: return 0;
		}
	}
	// @__NO_SIDE_EFFECTS__
	function reactive(target) {
		if (/* @__PURE__ */ isReadonly(target)) return target;
		return createReactiveObject(target, false, mutableHandlers, mutableCollectionHandlers, reactiveMap);
	}
	// @__NO_SIDE_EFFECTS__
	function readonly(target) {
		return createReactiveObject(target, true, readonlyHandlers, readonlyCollectionHandlers, readonlyMap);
	}
	// @__NO_SIDE_EFFECTS__
	function shallowReadonly(target) {
		return createReactiveObject(target, true, shallowReadonlyHandlers, shallowReadonlyCollectionHandlers, shallowReadonlyMap);
	}
	function createReactiveObject(target, isReadonly2, baseHandlers, collectionHandlers, proxyMap) {
		if (!isObject(target)) {
			if (!!(process.env.NODE_ENV !== "production")) warn$2(\`value cannot be made \${isReadonly2 ? "readonly" : "reactive"}: \${String(target)}\`);
			return target;
		}
		if (target["__v_raw"] && !(isReadonly2 && target["__v_isReactive"])) return target;
		if (target["__v_skip"] || !Object.isExtensible(target)) return target;
		const existingProxy = proxyMap.get(target);
		if (existingProxy) return existingProxy;
		const targetType = targetTypeMap(toRawType(target));
		if (targetType === 0) return target;
		const proxy = new Proxy(target, targetType === 2 ? collectionHandlers : baseHandlers);
		proxyMap.set(target, proxy);
		return proxy;
	}
	// @__NO_SIDE_EFFECTS__
	function isReactive(value) {
		if (/* @__PURE__ */ isReadonly(value)) return /* @__PURE__ */ isReactive(value["__v_raw"]);
		return !!(value && value["__v_isReactive"]);
	}
	// @__NO_SIDE_EFFECTS__
	function isReadonly(value) {
		return !!(value && value["__v_isReadonly"]);
	}
	// @__NO_SIDE_EFFECTS__
	function isShallow(value) {
		return !!(value && value["__v_isShallow"]);
	}
	// @__NO_SIDE_EFFECTS__
	function isProxy(value) {
		return value ? !!value["__v_raw"] : false;
	}
	// @__NO_SIDE_EFFECTS__
	function toRaw(observed) {
		const raw = observed && observed["__v_raw"];
		return raw ? /* @__PURE__ */ toRaw(raw) : observed;
	}
	function markRaw(value) {
		if (!hasOwn(value, "__v_skip") && Object.isExtensible(value)) def(value, "__v_skip", true);
		return value;
	}
	const toReactive = (value) => isObject(value) ? /* @__PURE__ */ reactive(value) : value;
	const toReadonly = (value) => isObject(value) ? /* @__PURE__ */ readonly(value) : value;
	// @__NO_SIDE_EFFECTS__
	function isRef(r) {
		return r ? r["__v_isRef"] === true : false;
	}
	function unref(ref2) {
		return /* @__PURE__ */ isRef(ref2) ? ref2.value : ref2;
	}
	const shallowUnwrapHandlers = {
		get: (target, key, receiver) => key === "__v_raw" ? target : unref(Reflect.get(target, key, receiver)),
		set: (target, key, value, receiver) => {
			const oldValue = target[key];
			if (/* @__PURE__ */ isRef(oldValue) && !/* @__PURE__ */ isRef(value)) {
				oldValue.value = value;
				return true;
			} else return Reflect.set(target, key, value, receiver);
		}
	};
	function proxyRefs(objectWithRefs) {
		return /* @__PURE__ */ isReactive(objectWithRefs) ? objectWithRefs : new Proxy(objectWithRefs, shallowUnwrapHandlers);
	}
	const INITIAL_WATCHER_VALUE = {};
	const cleanupMap = /* @__PURE__ */ new WeakMap();
	let activeWatcher = void 0;
	function onWatcherCleanup(cleanupFn, failSilently = false, owner = activeWatcher) {
		if (owner) {
			let cleanups = cleanupMap.get(owner);
			if (!cleanups) cleanupMap.set(owner, cleanups = []);
			cleanups.push(cleanupFn);
		} else if (!!(process.env.NODE_ENV !== "production") && !failSilently) warn$2(\`onWatcherCleanup() was called when there was no active watcher to associate with.\`);
	}
	function watch(source, cb, options = EMPTY_OBJ) {
		const { immediate, deep, once, scheduler, augmentJob, call } = options;
		const warnInvalidSource = (s) => {
			(options.onWarn || warn$2)(\`Invalid watch source: \`, s, \`A watch source can only be a getter/effect function, a ref, a reactive object, or an array of these types.\`);
		};
		const reactiveGetter = (source2) => {
			if (deep) return source2;
			if (/* @__PURE__ */ isShallow(source2) || deep === false || deep === 0) return traverse(source2, 1);
			return traverse(source2);
		};
		let effect;
		let getter;
		let cleanup;
		let boundCleanup;
		let forceTrigger = false;
		let isMultiSource = false;
		if (/* @__PURE__ */ isRef(source)) {
			getter = () => source.value;
			forceTrigger = /* @__PURE__ */ isShallow(source);
		} else if (/* @__PURE__ */ isReactive(source)) {
			getter = () => reactiveGetter(source);
			forceTrigger = true;
		} else if (isArray(source)) {
			isMultiSource = true;
			forceTrigger = source.some((s) => /* @__PURE__ */ isReactive(s) || /* @__PURE__ */ isShallow(s));
			getter = () => source.map((s) => {
				if (/* @__PURE__ */ isRef(s)) return s.value;
				else if (/* @__PURE__ */ isReactive(s)) return reactiveGetter(s);
				else if (isFunction(s)) return call ? call(s, 2) : s();
				else process.env.NODE_ENV !== "production" && warnInvalidSource(s);
			});
		} else if (isFunction(source)) {
			if (cb) getter = call ? () => call(source, 2) : source;
			else getter = () => {
				if (cleanup) {
					pauseTracking();
					try {
						cleanup();
					} finally {
						resetTracking();
					}
				}
				const currentEffect = activeWatcher;
				activeWatcher = effect;
				try {
					return call ? call(source, 3, [boundCleanup]) : source(boundCleanup);
				} finally {
					activeWatcher = currentEffect;
				}
			};
		} else {
			getter = NOOP;
			process.env.NODE_ENV !== "production" && warnInvalidSource(source);
		}
		if (cb && deep) {
			const baseGetter = getter;
			const depth = deep === true ? Infinity : deep;
			getter = () => traverse(baseGetter(), depth);
		}
		const watchHandle = () => {
			effect.stop();
		};
		if (once && cb) {
			const _cb = cb;
			cb = (...args) => {
				try {
					return _cb(...args);
				} finally {
					watchHandle();
				}
			};
		}
		let oldValue = isMultiSource ? new Array(source.length).fill(INITIAL_WATCHER_VALUE) : INITIAL_WATCHER_VALUE;
		const job = (immediateFirstRun) => {
			if (!(effect.flags & 1) || !effect.dirty && !immediateFirstRun) return;
			if (cb) {
				const newValue = effect.run();
				if (immediateFirstRun || deep || forceTrigger || (isMultiSource ? newValue.some((v, i) => hasChanged(v, oldValue[i])) : hasChanged(newValue, oldValue))) {
					const currentWatcher = activeWatcher;
					pauseTracking();
					try {
						if (cleanup) cleanup();
						activeWatcher = effect;
						const args = [
							newValue,
							oldValue === INITIAL_WATCHER_VALUE ? void 0 : isMultiSource && oldValue[0] === INITIAL_WATCHER_VALUE ? [] : oldValue,
							boundCleanup
						];
						oldValue = newValue;
						call ? call(cb, 3, args) : cb(...args);
					} finally {
						activeWatcher = currentWatcher;
						resetTracking();
					}
				}
			} else effect.run();
		};
		if (augmentJob) augmentJob(job);
		effect = new ReactiveEffect(getter);
		effect.scheduler = scheduler ? () => scheduler(job, false) : job;
		boundCleanup = (fn) => onWatcherCleanup(fn, false, effect);
		cleanup = effect.onStop = () => {
			const cleanups = cleanupMap.get(effect);
			if (cleanups) {
				if (call) call(cleanups, 4);
				else for (const cleanup2 of cleanups) cleanup2();
				cleanupMap.delete(effect);
			}
		};
		if (!!(process.env.NODE_ENV !== "production")) {
			effect.onTrack = options.onTrack;
			effect.onTrigger = options.onTrigger;
		}
		if (cb) {
			if (immediate) job(true);
			else oldValue = effect.run();
		} else if (scheduler) scheduler(job.bind(null, true), true);
		else effect.run();
		watchHandle.pause = effect.pause.bind(effect);
		watchHandle.resume = effect.resume.bind(effect);
		watchHandle.stop = watchHandle;
		return watchHandle;
	}
	function traverse(value, depth = Infinity, seen) {
		if (depth <= 0 || !isObject(value) || value["__v_skip"]) return value;
		seen = seen || /* @__PURE__ */ new Map();
		if ((seen.get(value) || 0) >= depth) return value;
		seen.set(value, depth);
		depth--;
		if (/* @__PURE__ */ isRef(value)) traverse(value.value, depth, seen);
		else if (isArray(value)) for (let i = 0; i < value.length; i++) traverse(value[i], depth, seen);
		else if (isSet(value) || isMap(value)) value.forEach((v) => {
			traverse(v, depth, seen);
		});
		else if (isPlainObject(value)) {
			for (const key in value) traverse(value[key], depth, seen);
			for (const key of Object.getOwnPropertySymbols(value)) if (Object.prototype.propertyIsEnumerable.call(value, key)) traverse(value[key], depth, seen);
		}
		return value;
	}
	// ../../node_modules/.bun/@vue+runtime-core@3.5.44/node_modules/@vue/runtime-core/dist/runtime-core.esm-bundler.js
	/**
	* @vue/runtime-core v3.5.44
	* (c) 2018-present Yuxi (Evan) You and Vue contributors
	* @license MIT
	**/
	const stack = [];
	function pushWarningContext(vnode) {
		stack.push(vnode);
	}
	function popWarningContext() {
		stack.pop();
	}
	let isWarning = false;
	function warn$1(msg, ...args) {
		if (isWarning) return;
		isWarning = true;
		pauseTracking();
		const instance = stack.length ? stack[stack.length - 1].component : null;
		const appWarnHandler = instance && instance.appContext.config.warnHandler;
		const trace = getComponentTrace();
		if (appWarnHandler) callWithErrorHandling(appWarnHandler, instance, 11, [
			msg + args.map((a) => {
				var _a, _b;
				return (_b = (_a = a.toString) == null ? void 0 : _a.call(a)) != null ? _b : JSON.stringify(a);
			}).join(""),
			instance && instance.proxy,
			trace.map(({ vnode }) => \`at <\${formatComponentName(instance, vnode.type)}>\`).join("\\n"),
			trace
		]);
		else {
			const warnArgs = [\`[Vue warn]: \${msg}\`, ...args];
			if (trace.length && true) warnArgs.push(\`
\`, ...formatTrace(trace));
			console.warn(...warnArgs);
		}
		resetTracking();
		isWarning = false;
	}
	function getComponentTrace() {
		let currentVNode = stack[stack.length - 1];
		if (!currentVNode) return [];
		const normalizedStack = [];
		while (currentVNode) {
			const last = normalizedStack[0];
			if (last && last.vnode === currentVNode) last.recurseCount++;
			else normalizedStack.push({
				vnode: currentVNode,
				recurseCount: 0
			});
			const parentInstance = currentVNode.component && currentVNode.component.parent;
			currentVNode = parentInstance && parentInstance.vnode;
		}
		return normalizedStack;
	}
	function formatTrace(trace) {
		const logs = [];
		trace.forEach((entry, i) => {
			logs.push(...i === 0 ? [] : [\`
\`], ...formatTraceEntry(entry));
		});
		return logs;
	}
	function formatTraceEntry({ vnode, recurseCount }) {
		const postfix = recurseCount > 0 ? \`... (\${recurseCount} recursive calls)\` : \`\`;
		const isRoot = vnode.component ? vnode.component.parent == null : false;
		const open = \` at <\${formatComponentName(vnode.component, vnode.type, isRoot)}\`;
		const close = \`>\` + postfix;
		return vnode.props ? [
			open,
			...formatProps(vnode.props),
			close
		] : [open + close];
	}
	function formatProps(props) {
		const res = [];
		const keys = Object.keys(props);
		keys.slice(0, 3).forEach((key) => {
			res.push(...formatProp(key, props[key]));
		});
		if (keys.length > 3) res.push(\` ...\`);
		return res;
	}
	function formatProp(key, value, raw) {
		if (isString(value)) {
			value = JSON.stringify(value);
			return raw ? value : [\`\${key}=\${value}\`];
		} else if (typeof value === "number" || typeof value === "boolean" || value == null) return raw ? value : [\`\${key}=\${value}\`];
		else if (/* @__PURE__ */ isRef(value)) {
			value = formatProp(key, /* @__PURE__ */ toRaw(value.value), true);
			return raw ? value : [
				\`\${key}=Ref<\`,
				value,
				\`>\`
			];
		} else if (isFunction(value)) return [\`\${key}=fn\${value.name ? \`<\${value.name}>\` : \`\`}\`];
		else {
			value = /* @__PURE__ */ toRaw(value);
			return raw ? value : [\`\${key}=\`, value];
		}
	}
	const ErrorTypeStrings$1 = {
		["sp"]: "serverPrefetch hook",
		["bc"]: "beforeCreate hook",
		["c"]: "created hook",
		["bm"]: "beforeMount hook",
		["m"]: "mounted hook",
		["bu"]: "beforeUpdate hook",
		["u"]: "updated",
		["bum"]: "beforeUnmount hook",
		["um"]: "unmounted hook",
		["a"]: "activated hook",
		["da"]: "deactivated hook",
		["ec"]: "errorCaptured hook",
		["rtc"]: "renderTracked hook",
		["rtg"]: "renderTriggered hook",
		[0]: "setup function",
		[1]: "render function",
		[2]: "watcher getter",
		[3]: "watcher callback",
		[4]: "watcher cleanup function",
		[5]: "native event handler",
		[6]: "component event handler",
		[7]: "vnode hook",
		[8]: "directive hook",
		[9]: "transition hook",
		[10]: "app errorHandler",
		[11]: "app warnHandler",
		[12]: "ref function",
		[13]: "async component loader",
		[14]: "scheduler flush",
		[15]: "component update",
		[16]: "app unmount cleanup function"
	};
	function callWithErrorHandling(fn, instance, type, args) {
		try {
			return args ? fn(...args) : fn();
		} catch (err) {
			handleError(err, instance, type);
		}
	}
	function callWithAsyncErrorHandling(fn, instance, type, args) {
		if (isFunction(fn)) {
			const res = callWithErrorHandling(fn, instance, type, args);
			if (res && isPromise(res)) res.catch((err) => {
				handleError(err, instance, type);
			});
			return res;
		}
		if (isArray(fn)) {
			const values = [];
			for (let i = 0; i < fn.length; i++) values.push(callWithAsyncErrorHandling(fn[i], instance, type, args));
			return values;
		} else if (!!(process.env.NODE_ENV !== "production")) warn$1(\`Invalid value type passed to callWithAsyncErrorHandling(): \${typeof fn}\`);
	}
	function handleError(err, instance, type, throwInDev = true) {
		const contextVNode = instance ? instance.vnode : null;
		const { errorHandler, throwUnhandledErrorInProduction } = instance && instance.appContext.config || EMPTY_OBJ;
		if (instance) {
			let cur = instance.parent;
			const exposedInstance = instance.proxy;
			const errorInfo = !!(process.env.NODE_ENV !== "production") ? ErrorTypeStrings$1[type] : \`https://vuejs.org/error-reference/#runtime-\${type}\`;
			while (cur) {
				const errorCapturedHooks = cur.ec;
				if (errorCapturedHooks) {
					for (let i = 0; i < errorCapturedHooks.length; i++) if (errorCapturedHooks[i](err, exposedInstance, errorInfo) === false) return;
				}
				cur = cur.parent;
			}
			if (errorHandler) {
				pauseTracking();
				callWithErrorHandling(errorHandler, null, 10, [
					err,
					exposedInstance,
					errorInfo
				]);
				resetTracking();
				return;
			}
		}
		logError(err, type, contextVNode, throwInDev, throwUnhandledErrorInProduction);
	}
	function logError(err, type, contextVNode, throwInDev = true, throwInProd = false) {
		if (!!(process.env.NODE_ENV !== "production")) {
			const info = ErrorTypeStrings$1[type];
			if (contextVNode) pushWarningContext(contextVNode);
			warn$1(\`Unhandled error\${info ? \` during execution of \${info}\` : \`\`}\`);
			if (contextVNode) popWarningContext();
			if (throwInDev) throw err;
			else console.error(err);
		} else if (throwInProd) throw err;
		else console.error(err);
	}
	const queue = [];
	let flushIndex = -1;
	const pendingPostFlushCbs = [];
	let activePostFlushCbs = null;
	let postFlushIndex = 0;
	const resolvedPromise = /* @__PURE__ */ Promise.resolve();
	let currentFlushPromise = null;
	const RECURSION_LIMIT = 100;
	function nextTick(fn) {
		const p = currentFlushPromise || resolvedPromise;
		return fn ? p.then(this ? fn.bind(this) : fn) : p;
	}
	function findInsertionIndex(id) {
		let start = flushIndex + 1;
		let end = queue.length;
		while (start < end) {
			const middle = start + end >>> 1;
			const middleJob = queue[middle];
			const middleJobId = getId(middleJob);
			if (middleJobId < id || middleJobId === id && middleJob.flags & 2) start = middle + 1;
			else end = middle;
		}
		return start;
	}
	function queueJob(job) {
		if (!(job.flags & 1)) {
			const jobId = getId(job);
			const lastJob = queue[queue.length - 1];
			if (!lastJob || !(job.flags & 2) && jobId >= getId(lastJob)) queue.push(job);
			else queue.splice(findInsertionIndex(jobId), 0, job);
			job.flags |= 1;
			queueFlush();
		}
	}
	function queueFlush() {
		if (!currentFlushPromise) currentFlushPromise = resolvedPromise.then(flushJobs);
	}
	function queuePostFlushCb(cb) {
		if (!isArray(cb)) {
			if (activePostFlushCbs && cb.id === -1) activePostFlushCbs.splice(postFlushIndex + 1, 0, cb);
			else if (!(cb.flags & 1)) {
				pendingPostFlushCbs.push(cb);
				cb.flags |= 1;
			}
		} else for (let i = 0; i < cb.length; i++) pendingPostFlushCbs.push(cb[i]);
		queueFlush();
	}
	function flushPostFlushCbs(seen, skip, minUid = 0) {
		if (pendingPostFlushCbs.length) {
			let cbs = pendingPostFlushCbs;
			let kept = 0;
			if (skip) {
				cbs = [];
				for (let i = 0; i < pendingPostFlushCbs.length; i++) {
					const cb = pendingPostFlushCbs[i];
					if (cb.i !== void 0 ? !cb.i || cb.i.uid < minUid : skip.has(cb)) pendingPostFlushCbs[kept++] = cb;
					else cbs.push(cb);
				}
			}
			const deduped = [...new Set(cbs)].sort((a, b) => getId(a) - getId(b));
			pendingPostFlushCbs.length = kept;
			if (activePostFlushCbs) {
				for (let i = 0; i < deduped.length; i++) activePostFlushCbs.push(deduped[i]);
				return;
			}
			activePostFlushCbs = deduped;
			if (!!(process.env.NODE_ENV !== "production")) seen = seen || /* @__PURE__ */ new Map();
			for (postFlushIndex = 0; postFlushIndex < activePostFlushCbs.length; postFlushIndex++) {
				const cb = activePostFlushCbs[postFlushIndex];
				if (!!(process.env.NODE_ENV !== "production") && checkRecursiveUpdates(seen, cb)) continue;
				if (cb.flags & 4) cb.flags &= -2;
				if (!(cb.flags & 8)) cb();
				cb.flags &= -2;
			}
			activePostFlushCbs = null;
			postFlushIndex = 0;
		}
	}
	const getId = (job) => job.id == null ? job.flags & 2 ? -1 : Infinity : job.id;
	function flushJobs(seen) {
		if (!!(process.env.NODE_ENV !== "production")) seen = seen || /* @__PURE__ */ new Map();
		const check = !!(process.env.NODE_ENV !== "production") ? (job) => checkRecursiveUpdates(seen, job) : NOOP;
		try {
			for (flushIndex = 0; flushIndex < queue.length; flushIndex++) {
				const job = queue[flushIndex];
				if (job && !(job.flags & 8)) {
					if (!!(process.env.NODE_ENV !== "production") && check(job)) continue;
					if (job.flags & 4) job.flags &= -2;
					callWithErrorHandling(job, job.i, job.i ? 15 : 14);
					if (!(job.flags & 4)) job.flags &= -2;
				}
			}
		} finally {
			for (; flushIndex < queue.length; flushIndex++) {
				const job = queue[flushIndex];
				if (job) job.flags &= -2;
			}
			flushIndex = -1;
			queue.length = 0;
			flushPostFlushCbs(seen);
			currentFlushPromise = null;
			if (queue.length || pendingPostFlushCbs.length) flushJobs(seen);
		}
	}
	function checkRecursiveUpdates(seen, fn) {
		const count = seen.get(fn) || 0;
		if (count > RECURSION_LIMIT) {
			const instance = fn.i;
			const componentName = instance && getComponentName(instance.type);
			handleError(\`Maximum recursive updates exceeded\${componentName ? \` in component <\${componentName}>\` : \`\`}. This means you have a reactive effect that is mutating its own dependencies and thus recursively triggering itself. Possible sources include component template, render function, updated hook or watcher source function.\`, null, 10);
			return true;
		}
		seen.set(fn, count + 1);
		return false;
	}
	const hmrDirtyComponents = /* @__PURE__ */ new Map();
	if (!!(process.env.NODE_ENV !== "production")) getGlobalThis().__VUE_HMR_RUNTIME__ = {
		createRecord: tryWrap(createRecord),
		rerender: tryWrap(rerender),
		reload: tryWrap(reload)
	};
	const map = /* @__PURE__ */ new Map();
	function createRecord(id, initialDef) {
		if (map.has(id)) return false;
		map.set(id, {
			initialDef: normalizeClassComponent(initialDef),
			instances: /* @__PURE__ */ new Set()
		});
		return true;
	}
	function normalizeClassComponent(component) {
		return isClassComponent(component) ? component.__vccOpts : component;
	}
	function rerender(id, newRender) {
		const record = map.get(id);
		if (!record) return;
		record.initialDef.render = newRender;
		[...record.instances].forEach((instance) => {
			if (newRender) {
				instance.render = newRender;
				normalizeClassComponent(instance.type).render = newRender;
			}
			instance.renderCache = [];
			if (!(instance.job.flags & 8)) instance.update();
		});
	}
	function reload(id, newComp) {
		const record = map.get(id);
		if (!record) return;
		newComp = normalizeClassComponent(newComp);
		updateComponentDef(record.initialDef, newComp);
		const instances = [...record.instances];
		for (let i = 0; i < instances.length; i++) {
			const instance = instances[i];
			const oldComp = normalizeClassComponent(instance.type);
			let dirtyInstances = hmrDirtyComponents.get(oldComp);
			if (!dirtyInstances) {
				if (oldComp !== record.initialDef) updateComponentDef(oldComp, newComp);
				hmrDirtyComponents.set(oldComp, dirtyInstances = /* @__PURE__ */ new Set());
			}
			dirtyInstances.add(instance);
			instance.appContext.propsCache.delete(instance.type);
			instance.appContext.emitsCache.delete(instance.type);
			instance.appContext.optionsCache.delete(instance.type);
			if (instance.ceReload) {
				dirtyInstances.add(instance);
				instance.ceReload(newComp.styles);
				dirtyInstances.delete(instance);
			} else if (instance.parent) queueJob(() => {
				if (!(instance.job.flags & 8)) {
					instance.parent.update();
					dirtyInstances.delete(instance);
				}
			});
			else if (instance.appContext.reload) instance.appContext.reload();
			else if (typeof window !== "undefined") window.location.reload();
			else console.warn("[HMR] Root or manually mounted instance modified. Full reload required.");
			if (instance.root.ce && instance !== instance.root) instance.root.ce._removeChildStyle(oldComp);
		}
		queuePostFlushCb(() => {
			hmrDirtyComponents.clear();
		});
	}
	function updateComponentDef(oldComp, newComp) {
		extend(oldComp, newComp);
		for (const key in oldComp) if (key !== "__file" && !(key in newComp)) delete oldComp[key];
	}
	function tryWrap(fn) {
		return (id, arg) => {
			try {
				return fn(id, arg);
			} catch (e) {
				console.error(e);
				console.warn(\`[HMR] Something went wrong during Vue component hot-reload. Full reload required.\`);
			}
		};
	}
	let currentRenderingInstance = null;
	let currentScopeId = null;
	function inject(key, defaultValue, treatDefaultAsFactory = false) {
		const instance = getCurrentInstance();
		if (instance || currentApp) {
			let provides = currentApp ? currentApp._context.provides : instance ? instance.parent == null || instance.ce ? instance.vnode.appContext && instance.vnode.appContext.provides : instance.parent.provides : void 0;
			if (provides && key in provides) return provides[key];
			else if (arguments.length > 1) return treatDefaultAsFactory && isFunction(defaultValue) ? defaultValue.call(instance && instance.proxy) : defaultValue;
			else if (!!(process.env.NODE_ENV !== "production")) warn$1(\`injection "\${String(key)}" not found.\`);
		} else if (!!(process.env.NODE_ENV !== "production")) warn$1(\`inject() can only be used inside setup() or functional components.\`);
	}
	const ssrContextKey = /* @__PURE__ */ Symbol.for("v-scx");
	const useSSRContext = () => {
		{
			const ctx = inject(ssrContextKey);
			if (!ctx) process.env.NODE_ENV !== "production" && warn$1(\`Server rendering context not provided. Make sure to only call useSSRContext() conditionally in the server build.\`);
			return ctx;
		}
	};
	function doWatch(source, cb, options = EMPTY_OBJ) {
		const { immediate, deep, flush, once } = options;
		if (!!(process.env.NODE_ENV !== "production") && !cb) {
			if (immediate !== void 0) warn$1(\`watch() "immediate" option is only respected when using the watch(source, callback, options?) signature.\`);
			if (deep !== void 0) warn$1(\`watch() "deep" option is only respected when using the watch(source, callback, options?) signature.\`);
			if (once !== void 0) warn$1(\`watch() "once" option is only respected when using the watch(source, callback, options?) signature.\`);
		}
		const baseWatchOptions = extend({}, options);
		if (!!(process.env.NODE_ENV !== "production")) baseWatchOptions.onWarn = warn$1;
		const runsImmediately = cb && immediate || !cb && flush !== "post";
		let ssrCleanup;
		if (isInSSRComponentSetup) {
			if (flush === "sync") {
				const ctx = useSSRContext();
				ssrCleanup = ctx.__watcherHandles || (ctx.__watcherHandles = []);
			} else if (!runsImmediately) {
				const watchStopHandle = () => {};
				watchStopHandle.stop = NOOP;
				watchStopHandle.resume = NOOP;
				watchStopHandle.pause = NOOP;
				return watchStopHandle;
			}
		}
		const instance = currentInstance;
		baseWatchOptions.call = (fn, type, args) => callWithAsyncErrorHandling(fn, instance, type, args);
		let isPre = false;
		if (flush === "post") baseWatchOptions.scheduler = (job) => {
			job.i = instance;
			queuePostRenderEffect(job, instance && instance.suspense);
		};
		else if (flush !== "sync") {
			isPre = true;
			baseWatchOptions.scheduler = (job, isFirstRun) => {
				if (isFirstRun) job();
				else queueJob(job);
			};
		}
		baseWatchOptions.augmentJob = (job) => {
			if (cb) job.flags |= 4;
			if (isPre) {
				job.flags |= 2;
				if (instance) {
					job.id = instance.uid;
					job.i = instance;
				}
			}
		};
		const watchHandle = watch(source, cb, baseWatchOptions);
		if (isInSSRComponentSetup) {
			if (ssrCleanup) ssrCleanup.push(watchHandle);
			else if (runsImmediately) watchHandle();
		}
		return watchHandle;
	}
	function instanceWatch(source, value, options) {
		const publicThis = this.proxy;
		const getter = isString(source) ? source.includes(".") ? createPathGetter(publicThis, source) : () => publicThis[source] : source.bind(publicThis, publicThis);
		let cb;
		if (isFunction(value)) cb = value;
		else {
			cb = value.handler;
			options = value;
		}
		const reset = setCurrentInstance(this);
		const res = doWatch(getter, cb.bind(publicThis), options);
		reset();
		return res;
	}
	function createPathGetter(ctx, path) {
		const segments = path.split(".");
		return () => {
			let cur = ctx;
			for (let i = 0; i < segments.length && cur; i++) cur = cur[segments[i]];
			return cur;
		};
	}
	const isTeleport = (type) => type.__isTeleport;
	function findNonCommentChild(children) {
		let child = children[0];
		if (children.length > 1) {
			let hasFound = false;
			for (const c of children) if (c.type !== Comment) {
				if (!!(process.env.NODE_ENV !== "production") && hasFound) {
					warn$1("<transition> can only be used on a single element or component. Use <transition-group> for lists.");
					break;
				}
				child = c;
				hasFound = true;
				if (!!!(process.env.NODE_ENV !== "production")) break;
			}
		}
		return child;
	}
	function getInnerChild$1(vnode) {
		if (!isKeepAlive(vnode)) {
			if (isTeleport(vnode.type) && vnode.children) return findNonCommentChild(vnode.children);
			return vnode;
		}
		if (vnode.component) return vnode.component.subTree;
		const { shapeFlag, children } = vnode;
		if (children) {
			if (shapeFlag & 16) return children[0];
			if (shapeFlag & 32 && isFunction(children.default)) return children.default();
		}
	}
	function setTransitionHooks(vnode, hooks) {
		if (vnode.shapeFlag & 6 && vnode.component) {
			vnode.transition = hooks;
			const subTree = vnode.component.subTree;
			setTransitionHooks(isTeleport(subTree.type) ? getInnerChild$1(subTree) || subTree : subTree, hooks);
		} else if (vnode.shapeFlag & 128) {
			vnode.ssContent.transition = hooks.clone(vnode.ssContent);
			vnode.ssFallback.transition = hooks.clone(vnode.ssFallback);
		} else {
			vnode.transition = hooks;
			if (vnode.type === Fragment && isArray(vnode.children)) {
				const child = filterSingleRoot(vnode.children, false);
				if (child) setTransitionHooks(child, hooks);
			}
		}
	}
	getGlobalThis().requestIdleCallback;
	getGlobalThis().cancelIdleCallback;
	const isKeepAlive = (vnode) => vnode.type.__isKeepAlive;
	const NULL_DYNAMIC_COMPONENT = /* @__PURE__ */ Symbol.for("v-ndc");
	const getPublicInstance = (i) => {
		if (!i) return null;
		if (isStatefulComponent(i)) return getComponentPublicInstance(i);
		return getPublicInstance(i.parent);
	};
	const resolveDevRootEl = (vnode) => {
		let found = false;
		while (true) {
			if (vnode.patchFlag > 0 && vnode.patchFlag & 2048) {
				const root = filterSingleRoot(vnode.children);
				if (!root) return;
				vnode = root;
				found = true;
				continue;
			}
			const component = vnode.component;
			if (component && component.subTree) {
				vnode = component.subTree;
				continue;
			}
			const suspense = vnode.suspense;
			if (suspense && suspense.activeBranch) {
				vnode = suspense.activeBranch;
				continue;
			}
			return found ? vnode.el : void 0;
		}
	};
	const getDevRootFragmentEl = (i) => {
		const el = i.subTree && resolveDevRootEl(i.subTree);
		return el === void 0 ? i.vnode.el : el;
	};
	const publicPropertiesMap = /* @__PURE__ */ extend(/* @__PURE__ */ Object.create(null), {
		$: (i) => i,
		$el: (i) => !!(process.env.NODE_ENV !== "production") ? getDevRootFragmentEl(i) : i.vnode.el,
		$data: (i) => i.data,
		$props: (i) => !!(process.env.NODE_ENV !== "production") ? /* @__PURE__ */ shallowReadonly(i.props) : i.props,
		$attrs: (i) => !!(process.env.NODE_ENV !== "production") ? /* @__PURE__ */ shallowReadonly(i.attrs) : i.attrs,
		$slots: (i) => !!(process.env.NODE_ENV !== "production") ? /* @__PURE__ */ shallowReadonly(i.slots) : i.slots,
		$refs: (i) => !!(process.env.NODE_ENV !== "production") ? /* @__PURE__ */ shallowReadonly(i.refs) : i.refs,
		$parent: (i) => getPublicInstance(i.parent),
		$root: (i) => getPublicInstance(i.root),
		$host: (i) => i.ce,
		$emit: (i) => i.emit,
		$options: (i) => resolveMergedOptions(i),
		$forceUpdate: (i) => i.f || (i.f = () => {
			queueJob(i.update);
		}),
		$nextTick: (i) => i.n || (i.n = nextTick.bind(i.proxy)),
		$watch: (i) => instanceWatch.bind(i)
	});
	const hasSetupBinding = (state, key) => state !== EMPTY_OBJ && !state.__isScriptSetup && hasOwn(state, key);
	const PublicInstanceProxyHandlers = {
		get({ _: instance }, key) {
			if (key === "__v_skip") return true;
			const { ctx, setupState, data, props, accessCache, type, appContext } = instance;
			if (!!(process.env.NODE_ENV !== "production") && key === "__isVue") return true;
			if (key[0] !== "$") {
				const n = accessCache[key];
				if (n !== void 0) switch (n) {
					case 1: return setupState[key];
					case 2: return data[key];
					case 4: return ctx[key];
					case 3: return props[key];
				}
				else if (hasSetupBinding(setupState, key)) {
					accessCache[key] = 1;
					return setupState[key];
				} else if (data !== EMPTY_OBJ && hasOwn(data, key)) {
					accessCache[key] = 2;
					return data[key];
				} else if (hasOwn(props, key)) {
					accessCache[key] = 3;
					return props[key];
				} else if (ctx !== EMPTY_OBJ && hasOwn(ctx, key)) {
					accessCache[key] = 4;
					return ctx[key];
				} else if (shouldCacheAccess) accessCache[key] = 0;
			}
			const publicGetter = publicPropertiesMap[key];
			let cssModule, globalProperties;
			if (publicGetter) {
				if (key === "$attrs") {
					track(instance.attrs, "get", "");
					process.env.NODE_ENV;
				} else if (!!(process.env.NODE_ENV !== "production") && key === "$slots") track(instance, "get", key);
				return publicGetter(instance);
			} else if ((cssModule = type.__cssModules) && (cssModule = cssModule[key])) return cssModule;
			else if (ctx !== EMPTY_OBJ && hasOwn(ctx, key)) {
				accessCache[key] = 4;
				return ctx[key];
			} else if (globalProperties = appContext.config.globalProperties, hasOwn(globalProperties, key)) return globalProperties[key];
			else if (!!(process.env.NODE_ENV !== "production") && currentRenderingInstance);
		},
		set({ _: instance }, key, value) {
			const { data, setupState, ctx } = instance;
			if (hasSetupBinding(setupState, key)) {
				setupState[key] = value;
				return true;
			} else if (!!(process.env.NODE_ENV !== "production") && setupState.__isScriptSetup && hasOwn(setupState, key)) {
				warn$1(\`Cannot mutate <script setup> binding "\${key}" from Options API.\`);
				return false;
			} else if (data !== EMPTY_OBJ && hasOwn(data, key)) {
				data[key] = value;
				return true;
			} else if (hasOwn(instance.props, key)) {
				process.env.NODE_ENV !== "production" && warn$1(\`Attempting to mutate prop "\${key}". Props are readonly.\`);
				return false;
			}
			if (key[0] === "$" && key.slice(1) in instance) {
				process.env.NODE_ENV !== "production" && warn$1(\`Attempting to mutate public property "\${key}". Properties starting with $ are reserved and readonly.\`);
				return false;
			} else if (!!(process.env.NODE_ENV !== "production") && key in instance.appContext.config.globalProperties) Object.defineProperty(ctx, key, {
				enumerable: true,
				configurable: true,
				value
			});
			else ctx[key] = value;
			return true;
		},
		has({ _: { data, setupState, accessCache, ctx, appContext, props, type } }, key) {
			let cssModules;
			return !!(accessCache[key] || data !== EMPTY_OBJ && key[0] !== "$" && hasOwn(data, key) || hasSetupBinding(setupState, key) || hasOwn(props, key) || hasOwn(ctx, key) || hasOwn(publicPropertiesMap, key) || hasOwn(appContext.config.globalProperties, key) || (cssModules = type.__cssModules) && cssModules[key]);
		},
		defineProperty(target, key, descriptor) {
			if (descriptor.get != null) target._.accessCache[key] = 0;
			else if (hasOwn(descriptor, "value")) this.set(target, key, descriptor.value, null);
			return Reflect.defineProperty(target, key, descriptor);
		}
	};
	if (!!(process.env.NODE_ENV !== "production") && true) PublicInstanceProxyHandlers.ownKeys = (target) => {
		warn$1(\`Avoid app logic that relies on enumerating keys on a component instance. The keys will be empty in production mode to avoid performance overhead.\`);
		return Reflect.ownKeys(target);
	};
	function normalizePropsOrEmits(props) {
		return isArray(props) ? props.reduce((normalized, p) => (normalized[p] = null, normalized), {}) : props;
	}
	let shouldCacheAccess = true;
	function resolveMergedOptions(instance) {
		const base = instance.type;
		const { mixins, extends: extendsOptions } = base;
		const { mixins: globalMixins, optionsCache: cache, config: { optionMergeStrategies } } = instance.appContext;
		const cached = cache.get(base);
		let resolved;
		if (cached) resolved = cached;
		else if (!globalMixins.length && !mixins && !extendsOptions) resolved = base;
		else {
			resolved = {};
			if (globalMixins.length) globalMixins.forEach((m) => mergeOptions(resolved, m, optionMergeStrategies, true));
			mergeOptions(resolved, base, optionMergeStrategies);
		}
		if (isObject(base)) cache.set(base, resolved);
		return resolved;
	}
	function mergeOptions(to, from, strats, asMixin = false) {
		const { mixins, extends: extendsOptions } = from;
		if (extendsOptions) mergeOptions(to, extendsOptions, strats, true);
		if (mixins) mixins.forEach((m) => mergeOptions(to, m, strats, true));
		for (const key in from) if (asMixin && key === "expose") process.env.NODE_ENV !== "production" && warn$1(\`"expose" option is ignored when declared in mixins or extends. It should only be declared in the base component itself.\`);
		else {
			const strat = internalOptionMergeStrats[key] || strats && strats[key];
			to[key] = strat ? strat(to[key], from[key]) : from[key];
		}
		return to;
	}
	const internalOptionMergeStrats = {
		data: mergeDataFn,
		props: mergeEmitsOrPropsOptions,
		emits: mergeEmitsOrPropsOptions,
		methods: mergeObjectOptions,
		computed: mergeObjectOptions,
		beforeCreate: mergeAsArray,
		created: mergeAsArray,
		beforeMount: mergeAsArray,
		mounted: mergeAsArray,
		beforeUpdate: mergeAsArray,
		updated: mergeAsArray,
		beforeDestroy: mergeAsArray,
		beforeUnmount: mergeAsArray,
		destroyed: mergeAsArray,
		unmounted: mergeAsArray,
		activated: mergeAsArray,
		deactivated: mergeAsArray,
		errorCaptured: mergeAsArray,
		serverPrefetch: mergeAsArray,
		components: mergeObjectOptions,
		directives: mergeObjectOptions,
		watch: mergeWatchOptions,
		provide: mergeDataFn,
		inject: mergeInject
	};
	function mergeDataFn(to, from) {
		if (!from) return to;
		if (!to) return from;
		return function mergedDataFn() {
			return extend(isFunction(to) ? to.call(this, this) : to, isFunction(from) ? from.call(this, this) : from);
		};
	}
	function mergeInject(to, from) {
		return mergeObjectOptions(normalizeInject(to), normalizeInject(from));
	}
	function normalizeInject(raw) {
		if (isArray(raw)) {
			const res = {};
			for (let i = 0; i < raw.length; i++) res[raw[i]] = raw[i];
			return res;
		}
		return raw;
	}
	function mergeAsArray(to, from) {
		return to ? [...new Set([].concat(to, from))] : from;
	}
	function mergeObjectOptions(to, from) {
		return to ? extend(/* @__PURE__ */ Object.create(null), to, from) : from;
	}
	function mergeEmitsOrPropsOptions(to, from) {
		if (to) {
			if (isArray(to) && isArray(from)) return [.../* @__PURE__ */ new Set([...to, ...from])];
			return extend(/* @__PURE__ */ Object.create(null), normalizePropsOrEmits(to), normalizePropsOrEmits(from != null ? from : {}));
		} else return from;
	}
	function mergeWatchOptions(to, from) {
		if (!to) return from;
		if (!from) return to;
		const merged = extend(/* @__PURE__ */ Object.create(null), to);
		for (const key in from) merged[key] = mergeAsArray(to[key], from[key]);
		return merged;
	}
	let currentApp = null;
	function filterSingleRoot(children, recurse = true) {
		let singleRoot;
		for (let i = 0; i < children.length; i++) {
			const child = children[i];
			if (isVNode(child)) {
				if (child.type !== Comment || child.children === "v-if") {
					if (singleRoot) return;
					else {
						singleRoot = child;
						if (!!(process.env.NODE_ENV !== "production") && recurse && singleRoot.patchFlag > 0 && singleRoot.patchFlag & 2048) return filterSingleRoot(singleRoot.children);
					}
				}
			} else return;
		}
		return singleRoot;
	}
	const internalObjectProto = {};
	const isInternalObject = (obj) => Object.getPrototypeOf(obj) === internalObjectProto;
	const queuePostRenderEffect = queueEffectWithSuspense;
	const isSuspense = (type) => type.__isSuspense;
	function queueEffectWithSuspense(fn, suspense) {
		if (suspense && suspense.pendingBranch) {
			if (isArray(fn)) suspense.effects.push(...fn);
			else suspense.effects.push(fn);
		} else queuePostFlushCb(fn);
	}
	const Fragment = /* @__PURE__ */ Symbol.for("v-fgt");
	const Text = /* @__PURE__ */ Symbol.for("v-txt");
	const Comment = /* @__PURE__ */ Symbol.for("v-cmt");
	function isVNode(value) {
		return value ? value.__v_isVNode === true : false;
	}
	const createVNodeWithArgsTransform = (...args) => {
		return _createVNode(...args);
	};
	const normalizeKey = ({ key }) => key != null ? key : null;
	const normalizeRef = ({ ref, ref_key, ref_for }) => {
		if (typeof ref === "number") ref = "" + ref;
		return ref != null ? isString(ref) || /* @__PURE__ */ isRef(ref) || isFunction(ref) ? {
			i: currentRenderingInstance,
			r: ref,
			k: ref_key,
			f: !!ref_for
		} : ref : null;
	};
	function createBaseVNode(type, props = null, children = null, patchFlag = 0, dynamicProps = null, shapeFlag = type === Fragment ? 0 : 1, isBlockNode = false, needFullChildrenNormalization = false) {
		const vnode = {
			__v_isVNode: true,
			__v_skip: true,
			type,
			props,
			key: props && normalizeKey(props),
			ref: props && normalizeRef(props),
			scopeId: currentScopeId,
			slotScopeIds: null,
			children,
			component: null,
			suspense: null,
			ssContent: null,
			ssFallback: null,
			dirs: null,
			transition: null,
			el: null,
			anchor: null,
			target: null,
			targetStart: null,
			targetAnchor: null,
			staticCount: 0,
			shapeFlag,
			patchFlag,
			dynamicProps,
			dynamicChildren: null,
			appContext: null,
			ctx: currentRenderingInstance
		};
		if (needFullChildrenNormalization) {
			normalizeChildren(vnode, children);
			if (shapeFlag & 128) type.normalize(vnode);
		} else if (children) vnode.shapeFlag |= isString(children) ? 8 : 16;
		if (!!(process.env.NODE_ENV !== "production") && vnode.key !== vnode.key) warn$1(\`VNode created with invalid key (NaN). VNode type:\`, vnode.type);
		if (!!(process.env.NODE_ENV !== "production") && props && vnode.shapeFlag & 1) {
			const overwritingProp = props.innerHTML != null ? "innerHTML" : props.textContent != null ? "textContent" : null;
			if (overwritingProp && hasContentChildren(vnode.children)) warn$1(\`The \\\`\${overwritingProp}\\\` prop on <\${vnode.type}> will override its children. Remove either the \\\`\${overwritingProp}\\\` prop or the children.\`);
		}
		return vnode;
	}
	function hasContentChildren(children) {
		if (isString(children)) return children !== "";
		if (isArray(children)) return children.length > 0;
		return false;
	}
	const createVNode = !!(process.env.NODE_ENV !== "production") ? createVNodeWithArgsTransform : _createVNode;
	function _createVNode(type, props = null, children = null, patchFlag = 0, dynamicProps = null, isBlockNode = false) {
		if (!type || type === NULL_DYNAMIC_COMPONENT) {
			if (!!(process.env.NODE_ENV !== "production") && !type) warn$1(\`Invalid vnode type when creating vnode: \${type}.\`);
			type = Comment;
		}
		if (isVNode(type)) {
			const cloned = cloneVNode(type, props, true);
			if (children) normalizeChildren(cloned, children);
			cloned.patchFlag = -2;
			return cloned;
		}
		if (isClassComponent(type)) type = type.__vccOpts;
		if (props) {
			props = guardReactiveProps(props);
			let { class: klass, style } = props;
			if (klass && !isString(klass)) props.class = normalizeClass(klass);
			if (isObject(style)) {
				if (/* @__PURE__ */ isProxy(style) && !isArray(style)) style = extend({}, style);
				props.style = normalizeStyle(style);
			}
		}
		const shapeFlag = isString(type) ? 1 : isSuspense(type) ? 128 : isTeleport(type) ? 64 : isObject(type) ? 4 : isFunction(type) ? 2 : 0;
		if (!!(process.env.NODE_ENV !== "production") && shapeFlag & 4 && /* @__PURE__ */ isProxy(type)) {
			type = /* @__PURE__ */ toRaw(type);
			warn$1(\`Vue received a Component that was made a reactive object. This can lead to unnecessary performance overhead and should be avoided by marking the component with \\\`markRaw\\\` or using \\\`shallowRef\\\` instead of \\\`ref\\\`.\`, \`
Component that was made reactive: \`, type);
		}
		return createBaseVNode(type, props, children, patchFlag, dynamicProps, shapeFlag, isBlockNode, true);
	}
	function guardReactiveProps(props) {
		if (!props) return null;
		return /* @__PURE__ */ isProxy(props) || isInternalObject(props) ? extend({}, props) : props;
	}
	function cloneVNode(vnode, extraProps, mergeRef = false, cloneTransition = false) {
		const { props, ref, patchFlag, children, transition } = vnode;
		const mergedProps = extraProps ? mergeProps(props || {}, extraProps) : props;
		const cloned = {
			__v_isVNode: true,
			__v_skip: true,
			type: vnode.type,
			props: mergedProps,
			key: mergedProps && normalizeKey(mergedProps),
			ref: extraProps && extraProps.ref ? mergeRef && ref ? isArray(ref) ? ref.concat(normalizeRef(extraProps)) : [ref, normalizeRef(extraProps)] : normalizeRef(extraProps) : ref,
			scopeId: vnode.scopeId,
			slotScopeIds: vnode.slotScopeIds,
			children: !!(process.env.NODE_ENV !== "production") && patchFlag === -1 && isArray(children) ? children.map(deepCloneVNode) : children,
			target: vnode.target,
			targetStart: vnode.targetStart,
			targetAnchor: vnode.targetAnchor,
			staticCount: vnode.staticCount,
			shapeFlag: vnode.shapeFlag,
			patchFlag: extraProps && vnode.type !== Fragment ? patchFlag === -1 ? 16 : patchFlag | 16 : patchFlag,
			dynamicProps: vnode.dynamicProps,
			dynamicChildren: vnode.dynamicChildren,
			appContext: vnode.appContext,
			dirs: vnode.dirs,
			transition,
			component: vnode.component,
			suspense: vnode.suspense,
			ssContent: vnode.ssContent && cloneVNode(vnode.ssContent),
			ssFallback: vnode.ssFallback && cloneVNode(vnode.ssFallback),
			placeholder: vnode.placeholder,
			el: vnode.el,
			anchor: vnode.anchor,
			ctx: vnode.ctx,
			ce: vnode.ce,
			cacheIndex: vnode.cacheIndex
		};
		if (transition && cloneTransition) setTransitionHooks(cloned, transition.clone(cloned));
		return cloned;
	}
	function deepCloneVNode(vnode) {
		const cloned = cloneVNode(vnode);
		if (isArray(vnode.children)) cloned.children = vnode.children.map(deepCloneVNode);
		return cloned;
	}
	function createTextVNode(text = " ", flag = 0) {
		return createVNode(Text, null, text, flag);
	}
	function normalizeChildren(vnode, children) {
		let type = 0;
		const { shapeFlag } = vnode;
		if (children == null) children = null;
		else if (isArray(children)) type = 16;
		else if (typeof children === "object") {
			if (shapeFlag & 65) {
				const slot = children.default;
				if (slot) {
					slot._c && (slot._d = false);
					normalizeChildren(vnode, slot());
					slot._c && (slot._d = true);
				}
				return;
			} else {
				type = 32;
				if (!children._ && !isInternalObject(children)) children._ctx = currentRenderingInstance;
			}
		} else if (isFunction(children)) {
			if (shapeFlag & 65) {
				normalizeChildren(vnode, { default: children });
				return;
			}
			children = {
				default: children,
				_ctx: currentRenderingInstance
			};
			type = 32;
		} else {
			children = String(children);
			if (shapeFlag & 64) {
				type = 16;
				children = [createTextVNode(children)];
			} else type = 8;
		}
		vnode.children = children;
		vnode.shapeFlag |= type;
	}
	function mergeProps(...args) {
		const ret = {};
		for (let i = 0; i < args.length; i++) {
			const toMerge = args[i];
			for (const key in toMerge) if (key === "class") {
				if (ret.class !== toMerge.class) ret.class = normalizeClass([ret.class, toMerge.class]);
			} else if (key === "style") ret.style = normalizeStyle([ret.style, toMerge.style]);
			else if (isOn(key)) {
				const existing = ret[key];
				const incoming = toMerge[key];
				if (incoming && existing !== incoming && !(isArray(existing) && existing.includes(incoming))) ret[key] = existing ? [].concat(existing, incoming) : incoming;
				else if (incoming == null && existing == null && !isModelListener(key)) ret[key] = incoming;
			} else if (key !== "") ret[key] = toMerge[key];
		}
		return ret;
	}
	let currentInstance = null;
	const getCurrentInstance = () => currentInstance || currentRenderingInstance;
	let internalSetCurrentInstance;
	{
		const g = getGlobalThis();
		const registerGlobalSetter = (key, setter) => {
			let setters;
			if (!(setters = g[key])) setters = g[key] = [];
			setters.push(setter);
			return (v) => {
				if (setters.length > 1) setters.forEach((set) => set(v));
				else setters[0](v);
			};
		};
		internalSetCurrentInstance = registerGlobalSetter(\`__VUE_INSTANCE_SETTERS__\`, (v) => currentInstance = v);
		registerGlobalSetter(\`__VUE_SSR_SETTERS__\`, (v) => isInSSRComponentSetup = v);
	}
	const setCurrentInstance = (instance) => {
		const prev = currentInstance;
		internalSetCurrentInstance(instance);
		instance.scope.on();
		return () => {
			instance.scope.off();
			internalSetCurrentInstance(prev);
		};
	};
	function isStatefulComponent(instance) {
		return instance.vnode.shapeFlag & 4;
	}
	let isInSSRComponentSetup = false;
	process.env.NODE_ENV;
	function getComponentPublicInstance(instance) {
		if (instance.exposed) return instance.exposeProxy || (instance.exposeProxy = new Proxy(proxyRefs(markRaw(instance.exposed)), {
			get(target, key) {
				if (key in target) return target[key];
				else if (key in publicPropertiesMap) return publicPropertiesMap[key](instance);
			},
			has(target, key) {
				return key in target || key in publicPropertiesMap;
			}
		}));
		else return instance.proxy;
	}
	const classifyRE = /(?:^|[-_])\\w/g;
	const classify = (str) => str.replace(classifyRE, (c) => c.toUpperCase()).replace(/[-_]/g, "");
	function getComponentName(Component, includeInferred = true) {
		return isFunction(Component) ? Component.displayName || Component.name : Component.name || includeInferred && Component.__name;
	}
	function formatComponentName(instance, Component, isRoot = false) {
		let name = getComponentName(Component);
		if (!name && Component.__file) {
			const match = Component.__file.match(/([^/\\\\]+)\\.\\w+$/);
			if (match) name = match[1];
		}
		if (!name && instance) {
			const inferFromRegistry = (registry) => {
				for (const key in registry) if (registry[key] === Component) return key;
			};
			name = inferFromRegistry(instance.components) || instance.parent && inferFromRegistry(instance.parent.type.components) || inferFromRegistry(instance.appContext.components);
		}
		return name ? classify(name) : isRoot ? \`App\` : \`Anonymous\`;
	}
	function isClassComponent(value) {
		return isFunction(value) && "__vccOpts" in value;
	}
	function initCustomFormatter() {
		if (!!!(process.env.NODE_ENV !== "production") || typeof window === "undefined") return;
		const vueStyle = { style: "color:#3ba776" };
		const numberStyle = { style: "color:#1677ff" };
		const stringStyle = { style: "color:#f5222d" };
		const keywordStyle = { style: "color:#eb2f96" };
		const formatter = {
			__vue_custom_formatter: true,
			header(obj) {
				if (!isObject(obj)) return null;
				if (obj.__isVue) return [
					"div",
					vueStyle,
					\`VueInstance\`
				];
				else if (/* @__PURE__ */ isRef(obj)) {
					pauseTracking();
					const value = obj.value;
					resetTracking();
					return [
						"div",
						{},
						[
							"span",
							vueStyle,
							genRefFlag(obj)
						],
						"<",
						formatValue(value),
						\`>\`
					];
				} else if (/* @__PURE__ */ isReactive(obj)) return [
					"div",
					{},
					[
						"span",
						vueStyle,
						/* @__PURE__ */ isShallow(obj) ? "ShallowReactive" : "Reactive"
					],
					"<",
					formatValue(obj),
					\`>\${/* @__PURE__ */ isReadonly(obj) ? \` (readonly)\` : \`\`}\`
				];
				else if (/* @__PURE__ */ isReadonly(obj)) return [
					"div",
					{},
					[
						"span",
						vueStyle,
						/* @__PURE__ */ isShallow(obj) ? "ShallowReadonly" : "Readonly"
					],
					"<",
					formatValue(obj),
					">"
				];
				return null;
			},
			hasBody(obj) {
				return obj && obj.__isVue;
			},
			body(obj) {
				if (obj && obj.__isVue) return [
					"div",
					{},
					...formatInstance(obj.$)
				];
			}
		};
		function formatInstance(instance) {
			const blocks = [];
			if (instance.type.props && instance.props) blocks.push(createInstanceBlock("props", /* @__PURE__ */ toRaw(instance.props)));
			if (instance.setupState !== EMPTY_OBJ) blocks.push(createInstanceBlock("setup", instance.setupState));
			if (instance.data !== EMPTY_OBJ) blocks.push(createInstanceBlock("data", /* @__PURE__ */ toRaw(instance.data)));
			const computed = extractKeys(instance, "computed");
			if (computed) blocks.push(createInstanceBlock("computed", computed));
			const injected = extractKeys(instance, "inject");
			if (injected) blocks.push(createInstanceBlock("injected", injected));
			blocks.push([
				"div",
				{},
				[
					"span",
					{ style: keywordStyle.style + ";opacity:0.66" },
					"$ (internal): "
				],
				["object", { object: instance }]
			]);
			return blocks;
		}
		function createInstanceBlock(type, target) {
			target = extend({}, target);
			if (!Object.keys(target).length) return ["span", {}];
			return [
				"div",
				{ style: "line-height:1.25em;margin-bottom:0.6em" },
				[
					"div",
					{ style: "color:#476582" },
					type
				],
				[
					"div",
					{ style: "padding-left:1.25em" },
					...Object.keys(target).map((key) => {
						return [
							"div",
							{},
							[
								"span",
								keywordStyle,
								key + ": "
							],
							formatValue(target[key], false)
						];
					})
				]
			];
		}
		function formatValue(v, asRaw = true) {
			if (typeof v === "number") return [
				"span",
				numberStyle,
				v
			];
			else if (typeof v === "string") return [
				"span",
				stringStyle,
				JSON.stringify(v)
			];
			else if (typeof v === "boolean") return [
				"span",
				keywordStyle,
				v
			];
			else if (isObject(v)) return ["object", { object: asRaw ? /* @__PURE__ */ toRaw(v) : v }];
			else return [
				"span",
				stringStyle,
				String(v)
			];
		}
		function extractKeys(instance, type) {
			const Comp = instance.type;
			if (isFunction(Comp)) return;
			const extracted = {};
			for (const key in instance.ctx) if (isKeyOfType(Comp, key, type)) extracted[key] = instance.ctx[key];
			return extracted;
		}
		function isKeyOfType(Comp, key, type) {
			const opts = Comp[type];
			if (isArray(opts) && opts.includes(key) || isObject(opts) && key in opts) return true;
			if (Comp.extends && isKeyOfType(Comp.extends, key, type)) return true;
			if (Comp.mixins && Comp.mixins.some((m) => isKeyOfType(m, key, type))) return true;
		}
		function genRefFlag(v) {
			if (/* @__PURE__ */ isShallow(v)) return \`ShallowRef\`;
			if (v.effect) return \`ComputedRef\`;
			return \`Ref\`;
		}
		if (window.devtoolsFormatters) window.devtoolsFormatters.push(formatter);
		else window.devtoolsFormatters = [formatter];
	}
	process.env.NODE_ENV;
	process.env.NODE_ENV;
	process.env.NODE_ENV;
	// ../../node_modules/.bun/vue@3.5.44+7524df1edfed9f02/node_modules/vue/dist/vue.runtime.esm-bundler.js
	/**
	* vue v3.5.44
	* (c) 2018-present Yuxi (Evan) You and Vue contributors
	* @license MIT
	**/
	function initDev() {
		initCustomFormatter();
	}
	if (!!(process.env.NODE_ENV !== "production")) initDev();
	// src/core/text.ts
	/**
	* The document text: an immutable, balanced tree of lines.
	*
	* Leaves hold up to \`LEAF_MAX\` lines, branches up to \`BRANCH_MAX\` children,
	* and every node knows its length and line count, so finding a line by
	* number or by offset walks one path from the root: O(log n). An edit copies
	* only that path and shares everything else with the old text, so keeping
	* old versions around (undo, a \`v-model:doc\` snapshot) costs next to
	* nothing.
	*
	* Offsets count UTF-16 code units, like the browser and language servers.
	* Lines are numbered from 1 and are joined by one \`\\n\`; a \`\\r\\n\` or a lone
	* \`\\r\` in the input becomes \`\\n\`.
	*/
	const LEAF_MAX = 64;
	const LEAF_MIN = 16;
	const BRANCH_MAX = 32;
	const BRANCH_MIN = 8;
	/** New leaves and branches start half full, so the next edits rarely split them. */
	const LEAF_FILL = 32;
	const BRANCH_FILL = 16;
	var Leaf = class {
		text;
		length;
		/** The longest line, in code units. */
		widest;
		constructor(text) {
			this.text = text;
			let length = text.length - 1;
			let widest = 0;
			for (const line of text) {
				length += line.length;
				if (line.length > widest) widest = line.length;
			}
			this.length = length;
			this.widest = widest;
		}
		get lines() {
			return this.text.length;
		}
	};
	var Branch = class {
		children;
		length;
		lines;
		widest;
		constructor(children) {
			this.children = children;
			let length = children.length - 1;
			let lines = 0;
			let widest = 0;
			for (const child of children) {
				length += child.length;
				lines += child.lines;
				if (child.widest > widest) widest = child.widest;
			}
			this.length = length;
			this.lines = lines;
			this.widest = widest;
		}
	};
	const isSmall = (node) => node instanceof Leaf ? node.text.length < LEAF_MIN : node.children.length < BRANCH_MIN;
	/** Cuts a list into nodes of about \`fill\` items each; never one smaller than half of it. */
	function chunk(items, fill, max, make) {
		if (items.length <= max) return [make(items)];
		const count = Math.ceil(items.length / fill);
		const size = Math.ceil(items.length / count);
		const out = [];
		for (let i = 0; i < items.length; i += size) out.push(make(items.slice(i, i + size)));
		return out;
	}
	const leaves = (lines) => chunk(lines, LEAF_FILL, LEAF_MAX, (part) => new Leaf(part));
	const branches = (nodes) => chunk(nodes, BRANCH_FILL, BRANCH_MAX, (part) => new Branch(part));
	/** Stacks nodes of one height into a single root. */
	function root(nodes) {
		while (nodes.length > 1) nodes = branches(nodes);
		let node = nodes[0] ?? new Leaf([""]);
		while (node instanceof Branch && node.children.length === 1) node = node.children[0];
		return node;
	}
	/** Joins two neighbours of the same height and cuts the result again if it grew too big. */
	function merge(a, b) {
		if (a instanceof Leaf && b instanceof Leaf) return leaves([...a.text, ...b.text]);
		return branches([...a.children, ...b.children]);
	}
	/** Merges every small node into a neighbour, so the tree stays shallow after deletes. */
	function settle(nodes) {
		if (nodes.length < 2 || !nodes.some(isSmall)) return nodes;
		const out = [];
		for (const node of nodes) {
			const last = out[out.length - 1];
			if (last && (isSmall(last) || isSmall(node))) out.splice(-1, 1, ...merge(last, node));
			else out.push(node);
		}
		return out;
	}
	/**
	* Replaces \`count\` lines from line index \`at\` (from 0) with \`insert\`, and
	* returns the nodes that take this one's place, all of its height.
	*/
	function splice(node, at, count, insert) {
		if (node instanceof Leaf) {
			const text = node.text.slice(0, at).concat(insert, node.text.slice(at + count));
			return text.length ? leaves(text) : [];
		}
		const children = [];
		let start = 0;
		let pending = insert;
		const last = node.children.length - 1;
		node.children.forEach((child, i) => {
			const end = start + child.lines;
			const holds = at < end || i === last && at === end;
			const overlaps = count > 0 && at < end && at + count > start;
			if (pending && holds && at >= start || overlaps) {
				const from = Math.max(at - start, 0);
				const to = Math.min(at + count - start, child.lines);
				children.push(...splice(child, from, Math.max(to - from, 0), pending ?? []));
				pending = null;
			} else children.push(child);
			start = end;
		});
		const settled = settle(children);
		if (!settled.length) return [];
		return branches(settled);
	}
	/**
	* Each node's text, kept once asked for. Nodes never change and an edit
	* makes new ones only along one path, so joining the whole text again
	* after an edit only joins that path: the engine strings together the
	* kept parts without copying them.
	*/
	const joined = /* @__PURE__ */ new WeakMap();
	function joinNode(node) {
		let text = joined.get(node);
		if (text !== void 0) return text;
		if (node instanceof Leaf) text = node.text.join("\\n");
		else {
			text = joinNode(node.children[0]);
			for (let i = 1; i < node.children.length; i++) text += "\\n" + joinNode(node.children[i]);
		}
		joined.set(node, text);
		return text;
	}
	/** Collects the text of lines \`from\`–\`to\` (indices from 0, \`to\` exclusive). */
	function collect(node, from, to, out) {
		if (node instanceof Leaf) {
			for (let i = from; i < to; i++) out.push(node.text[i]);
			return;
		}
		let start = 0;
		for (const child of node.children) {
			const end = start + child.lines;
			if (end > from && start < to) collect(child, Math.max(from - start, 0), Math.min(to - start, child.lines), out);
			if (end >= to) return;
			start = end;
		}
	}
	/** Splits text into lines, reading \`\\r\\n\` and a lone \`\\r\` as line breaks too. */
	function splitLines(text) {
		return text.split(/\\r\\n?|\\n/);
	}
	/** Where a text keeps its tree; a symbol rather than a private field, so a \`ref\` around a text keeps its type. */
	const NODE = Symbol("node");
	var CodeText = class CodeText {
		/** @internal */
		[NODE];
		constructor(node) {
			this[NODE] = node;
			markRaw(this);
		}
		/** The text of a string. */
		static of(text) {
			const lines = typeof text === "string" ? splitLines(text) : text.length ? text : [""];
			const parts = leaves(lines);
			if (typeof text === "string" && !text.includes("\\r")) {
				let at = 0;
				for (const leaf of parts) {
					joined.set(leaf, text.slice(at, at + leaf.length));
					at += leaf.length + 1;
				}
			}
			return new CodeText(root(parts));
		}
		/** An empty text: one empty line. */
		static empty = CodeText.of("");
		/** Length in UTF-16 code units, counting one per line break. */
		get length() {
			return this[NODE].length;
		}
		/** The number of lines, at least 1. */
		get lines() {
			return this[NODE].lines;
		}
		/** The length of the longest line, in code units. */
		get widest() {
			return this[NODE].widest;
		}
		/** Line \`n\`, counting from 1. */
		line(n) {
			if (n < 1 || n > this.lines) throw new RangeError(\`[@dou-ui/code] line \${n} is outside 1–\${this.lines}\`);
			let node = this[NODE];
			let index = n - 1;
			let from = 0;
			while (node instanceof Branch) for (const child of node.children) {
				if (index < child.lines) {
					node = child;
					break;
				}
				index -= child.lines;
				from += child.length + 1;
			}
			for (let i = 0; i < index; i++) from += node.text[i].length + 1;
			const text = node.text[index];
			return {
				number: n,
				from,
				to: from + text.length,
				text
			};
		}
		/** The text of line \`n\` (from 1); quicker than \`line(n).text\`, which also finds where it starts. */
		lineText(n) {
			if (n < 1 || n > this.lines) throw new RangeError(\`[@dou-ui/code] line \${n} is outside 1–\${this.lines}\`);
			let node = this[NODE];
			let index = n - 1;
			while (node instanceof Branch) for (const child of node.children) {
				if (index < child.lines) {
					node = child;
					break;
				}
				index -= child.lines;
			}
			return node.text[index];
		}
		/** The line that holds offset \`pos\`; a line break belongs to the line before it. */
		lineAt(pos) {
			if (pos < 0 || pos > this.length) throw new RangeError(\`[@dou-ui/code] offset \${pos} is outside 0–\${this.length}\`);
			let node = this[NODE];
			let from = 0;
			let number = 1;
			while (node instanceof Branch) for (const child of node.children) {
				const end = from + child.length;
				if (pos <= end) {
					node = child;
					break;
				}
				from = end + 1;
				number += child.lines;
			}
			for (const text of node.text) {
				const end = from + text.length;
				if (pos <= end) return {
					number,
					from,
					to: end,
					text
				};
				from = end + 1;
				number++;
			}
			throw new RangeError(\`[@dou-ui/code] offset \${pos} not found\`);
		}
		/** The text of lines \`from\`–\`to\`, both counted from 1 and included. */
		lineTexts(from, to = from) {
			const out = [];
			from = Math.max(from, 1);
			to = Math.min(to, this.lines);
			if (from <= to) collect(this[NODE], from - 1, to, out);
			return out;
		}
		/** The text between two offsets. */
		slice(from = 0, to = this.length) {
			from = Math.max(0, from);
			to = Math.min(this.length, to);
			if (from >= to) return "";
			const start = this.lineAt(from);
			if (to <= start.to) return start.text.slice(from - start.from, to - start.from);
			const end = this.lineAt(to);
			const lines = this.lineTexts(start.number, end.number);
			lines[0] = lines[0].slice(from - start.from);
			lines[lines.length - 1] = lines[lines.length - 1].slice(0, to - end.from);
			return lines.join("\\n");
		}
		/** A new text with \`from\`–\`to\` replaced by \`insert\`; this one stays as it is. */
		replace(from, to, insert) {
			if (from < 0 || to > this.length || from > to) throw new RangeError(\`[@dou-ui/code] range \${from}–\${to} is outside 0–\${this.length}\`);
			const lines = typeof insert === "string" ? splitLines(insert) : insert;
			if (from === to && lines.length === 1 && !lines[0]) return this;
			const start = this.lineAt(from);
			const end = to <= start.to ? start : this.lineAt(to);
			const head = start.text.slice(0, from - start.from);
			const tail = end.text.slice(to - end.from);
			const next = lines.slice();
			next[0] = head + next[0];
			next[next.length - 1] += tail;
			const nodes = splice(this[NODE], start.number - 1, end.number - start.number + 1, next);
			return new CodeText(root(nodes));
		}
		/** Every line, from 1 to the end. */
		toLines() {
			return this.lineTexts(1, this.lines);
		}
		/** The whole text, with \`\\n\` between lines. */
		toString() {
			return joinNode(this[NODE]);
		}
		/** Whether two texts hold the same characters. */
		eq(other) {
			if (other === this) return true;
			if (other.length !== this.length || other.lines !== this.lines) return false;
			const a = this.toLines();
			const b = other.toLines();
			for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
			return true;
		}
	};
	// src/core/diff.ts
	/**
	* The middle of the shortest edit path from \`a[aLo..aHi)\` to \`b[bLo..bHi)\`,
	* found from both ends at once (Myers, linear space), or \`null\` when the
	* two share nothing or it costs more than \`maxCost\` steps.
	*/
	function bisect(a, aLo, aHi, b, bLo, bHi, maxCost) {
		const n = aHi - aLo;
		const m = bHi - bLo;
		const maxD = Math.min(Math.ceil((n + m) / 2), maxCost);
		const offset = maxD + 1;
		const size = 2 * offset + 1;
		const v1 = new Int32Array(size).fill(-1);
		const v2 = new Int32Array(size).fill(-1);
		v1[offset + 1] = 0;
		v2[offset + 1] = 0;
		const delta = n - m;
		const front = (delta & 1) !== 0;
		let k1start = 0;
		let k1end = 0;
		let k2start = 0;
		let k2end = 0;
		for (let d = 0; d < maxD; d++) {
			for (let k1 = -d + k1start; k1 <= d - k1end; k1 += 2) {
				const i = offset + k1;
				let x1 = k1 === -d || k1 !== d && v1[i - 1] < v1[i + 1] ? v1[i + 1] : v1[i - 1] + 1;
				let y1 = x1 - k1;
				while (x1 < n && y1 < m && a[aLo + x1] === b[bLo + y1]) {
					x1++;
					y1++;
				}
				v1[i] = x1;
				if (x1 > n) k1end += 2;
				else if (y1 > m) k1start += 2;
				else if (front) {
					const j = offset + delta - k1;
					if (j >= 0 && j < size && v2[j] !== -1 && x1 >= n - v2[j]) return [x1, y1];
				}
			}
			for (let k2 = -d + k2start; k2 <= d - k2end; k2 += 2) {
				const i = offset + k2;
				let x2 = k2 === -d || k2 !== d && v2[i - 1] < v2[i + 1] ? v2[i + 1] : v2[i - 1] + 1;
				let y2 = x2 - k2;
				while (x2 < n && y2 < m && a[aHi - x2 - 1] === b[bHi - y2 - 1]) {
					x2++;
					y2++;
				}
				v2[i] = x2;
				if (x2 > n) k2end += 2;
				else if (y2 > m) k2start += 2;
				else if (!front) {
					const j = offset + delta - k2;
					if (j >= 0 && j < size && v1[j] !== -1) {
						const x1 = v1[j];
						const y1 = x1 - (j - offset);
						if (x1 >= n - x2) return [x1, y1];
					}
				}
			}
		}
		return null;
	}
	/** The changes from \`a[aLo..aHi)\` to \`b[bLo..bHi)\`, in order, pushed to \`out\`. */
	function diffRange(a, aLo, aHi, b, bLo, bHi, maxCost, out) {
		while (aLo < aHi && bLo < bHi && a[aLo] === b[bLo]) {
			aLo++;
			bLo++;
		}
		while (aLo < aHi && bLo < bHi && a[aHi - 1] === b[bHi - 1]) {
			aHi--;
			bHi--;
		}
		if (aLo === aHi && bLo === bHi) return;
		if (aLo === aHi || bLo === bHi) {
			out.push([
				aLo,
				aHi,
				bLo,
				bHi
			]);
			return;
		}
		const split = bisect(a, aLo, aHi, b, bLo, bHi, maxCost);
		if (!split) {
			out.push([
				aLo,
				aHi,
				bLo,
				bHi
			]);
			return;
		}
		diffRange(a, aLo, aLo + split[0], b, bLo, bLo + split[1], maxCost, out);
		diffRange(a, aLo + split[0], aHi, b, bLo + split[1], bHi, maxCost, out);
	}
	/** The changes between two lists, items compared with \`===\`, with touching ones joined. */
	function diffLists(a, b, maxCost) {
		const raw = [];
		diffRange(a, 0, a.length, b, 0, b.length, maxCost, raw);
		const out = [];
		for (const change of raw) {
			const last = out[out.length - 1];
			if (last && last[1] === change[0] && last[3] === change[2]) {
				last[1] = change[1];
				last[3] = change[3];
			} else out.push(change);
		}
		return out;
	}
	/** Words, runs of spaces, and single other characters (each CJK character on its own). */
	const TOKEN = /[\\p{L}\\p{N}_$]+|\\s+|[^]/gu;
	const CJK = /[⺀-鿿豈-﫿＀-￯]/u;
	function tokenize(text) {
		const tokens = [];
		const starts = [];
		for (const match of text.matchAll(TOKEN)) {
			const word = match[0];
			if (word.length > 1 && CJK.test(word)) for (let i = 0; i < word.length; i++) {
				tokens.push(word[i]);
				starts.push(match.index + i);
			}
			else {
				tokens.push(word);
				starts.push(match.index);
			}
		}
		starts.push(text.length);
		return {
			tokens,
			starts
		};
	}
	/** Above this many characters on both sides together, a block's words aren't compared. */
	const WORDS_LIMIT = 2e4;
	/** The words that differ between two blocks of text, at offsets \`aBase\` and \`bBase\`. */
	function diffWords(a, aBase, b, bBase, maxCost) {
		if (a.length + b.length > WORDS_LIMIT) return [];
		const ta = tokenize(a);
		const tb = tokenize(b);
		const changes = diffLists(ta.tokens, tb.tokens, maxCost);
		const joined = [];
		for (const change of changes) {
			const last = joined[joined.length - 1];
			if (last) {
				const gap = ta.starts[change[0]] - ta.starts[last[1]];
				const gapText = a.slice(ta.starts[last[1]], ta.starts[change[0]]);
				if (gap <= 1 || /^[ \\t]+$/.test(gapText)) {
					last[1] = change[1];
					last[3] = change[3];
					continue;
				}
			}
			joined.push([...change]);
		}
		let same = a.length;
		for (const [aFrom, aTo] of joined) same -= ta.starts[aTo] - ta.starts[aFrom];
		if (same < Math.min(a.length, b.length) * .3) return [];
		return joined.map(([aFrom, aTo, bFrom, bTo]) => ({
			original: {
				from: aBase + ta.starts[aFrom],
				to: aBase + ta.starts[aTo]
			},
			modified: {
				from: bBase + tb.starts[bFrom],
				to: bBase + tb.starts[bTo]
			}
		}));
	}
	/** The lines of a text; a plain split when there is no \`\\r\`, which is much faster. */
	const linesOf = (text) => text.includes("\\r") ? splitLines(text) : text.split("\\n");
	const squeeze = (text) => text.replace(/\\s+/g, " ").trim();
	/** Where each line starts in the text, plus where the text would go on after the last one. */
	function lineStarts(lines) {
		const starts = [];
		let pos = 0;
		for (const line of lines) {
			starts.push(pos);
			pos += line.length + 1;
		}
		starts.push(pos);
		return starts;
	}
	/**
	* The blocks of lines that differ between \`original\` and \`modified\`, in
	* order, each with the words that differ inside it. Lines are compared
	* whole (Myers' algorithm, in linear space).
	*/
	function diffText(original, modified, options = {}) {
		const maxCost = options.maxCost ?? 1e3;
		const aLines = linesOf(original);
		const bLines = linesOf(modified);
		const changes = options.ignoreWhitespace ? diffLists(aLines.map(squeeze), bLines.map(squeeze), maxCost) : diffLists(aLines, bLines, maxCost);
		const aStarts = lineStarts(aLines);
		const bStarts = lineStarts(bLines);
		const words = options.words !== false;
		return changes.map(([aFrom, aTo, bFrom, bTo]) => {
			const hunk = {
				originalStart: aFrom + 1,
				originalCount: aTo - aFrom,
				modifiedStart: bFrom + 1,
				modifiedCount: bTo - bFrom,
				parts: []
			};
			if (words && aTo > aFrom && bTo > bFrom) {
				const aText = aLines.slice(aFrom, aTo).join("\\n");
				const bText = bLines.slice(bFrom, bTo).join("\\n");
				hunk.parts = diffWords(aText, aStarts[aFrom], bText, bStarts[bFrom], maxCost);
			}
			return hunk;
		});
	}
	// src/language/stream.ts
	/**
	* A cursor over one line, handed to a language's \`token\` function. The
	* function reads one token from \`pos\` onward (at least one character) and
	* returns its kind; whatever it read becomes that token.
	*/
	var CodeStream = class {
		string;
		tabSize;
		/** Where the current token starts. */
		start = 0;
		/** Where reading continues. */
		pos = 0;
		/** Where this stream ends; a nesting language ends it early, e.g. at \`<\\/script>\`. */
		end;
		constructor(string, tabSize = 2) {
			this.string = string;
			this.tabSize = tabSize;
			this.end = string.length;
		}
		/** Whether the line is read to its end. */
		eol() {
			return this.pos >= this.end;
		}
		/** Whether the stream is at the line's first character that isn't whitespace. */
		sol() {
			for (let i = this.pos - 1; i >= 0; i--) {
				const code = this.string.charCodeAt(i);
				if (code === 32 || code >= 9 && code <= 13) continue;
				if (code < 128 || !SPACE.test(this.string[i])) return false;
			}
			return true;
		}
		/** The next character, without reading it. */
		peek() {
			return this.pos < this.end ? this.string[this.pos] : void 0;
		}
		/** Reads and returns the next character. */
		next() {
			return this.pos < this.end ? this.string[this.pos++] : void 0;
		}
		/** Reads the next character if it is \`match\` (a character, a set as a regex, or a test). */
		eat(match) {
			const ch = this.peek();
			if (ch === void 0) return void 0;
			if (!(typeof match === "string" ? ch === match : match instanceof RegExp ? match.test(ch) : match(ch))) return void 0;
			this.pos++;
			return ch;
		}
		/** Reads characters while they match; returns whether it read any. */
		eatWhile(match) {
			const from = this.pos;
			while (this.eat(match) !== void 0);
			return this.pos > from;
		}
		/** Reads whitespace. */
		eatSpace() {
			return this.eatWhile(isSpace);
		}
		/** Reads to the end of the stream. */
		skipToEnd() {
			this.pos = this.end;
		}
		/** Reads up to (not including) the next \`text\`; returns whether it was found. */
		skipTo(text) {
			const at = this.string.indexOf(text, this.pos);
			if (at < 0 || at >= this.end) return false;
			this.pos = at;
			return true;
		}
		match(pattern, consume = true, caseInsensitive = false) {
			if (typeof pattern === "string") {
				if (this.pos + pattern.length > this.end) return false;
				const ok = caseInsensitive ? this.string.slice(this.pos, this.pos + pattern.length).toLowerCase() === pattern.toLowerCase() : this.string.startsWith(pattern, this.pos);
				if (ok && consume) this.pos += pattern.length;
				return ok;
			}
			const rest = this.pos || this.end < this.string.length ? this.string.slice(this.pos, this.end) : this.string;
			if (pattern.global || pattern.sticky) pattern.lastIndex = 0;
			let found = pattern.exec(rest);
			if (pattern.global || pattern.sticky) pattern.lastIndex = 0;
			if (found && found.index !== 0) found = null;
			if (!found) return null;
			if (consume) this.pos += found[0].length;
			return found;
		}
		/** Steps back \`n\` characters. */
		backUp(n) {
			this.pos -= n;
		}
		/** The text of the current token so far. */
		current() {
			return this.string.slice(this.start, this.pos);
		}
		/** The line's indentation in columns. */
		indentation() {
			let col = 0;
			for (const ch of this.string) if (ch === " ") col++;
			else if (ch === "	") col = (Math.floor(col / this.tabSize) + 1) * this.tabSize;
			else break;
			return col;
		}
		/** The text after the stream, to the line's end (also past \`end\`). */
		rest() {
			return this.string.slice(this.pos);
		}
	};
	const SPACE = /\\s/;
	const isSpace = (ch) => ch === " " || ch === "	";
	// src/language/language.ts
	/** Every token kind, in a fixed order; tokens are stored by their index here. */
	const tokenTypes = [
		"keyword",
		"string",
		"number",
		"comment",
		"function",
		"type",
		"variable",
		"property",
		"operator",
		"punctuation",
		"tag",
		"attribute",
		"meta",
		"invalid",
		"heading",
		"strong",
		"emphasis",
		"link"
	];
	/** Lines longer than this are not read. */
	const MAX_LINE = 1e4;
	const typeIndex = new Map(tokenTypes.map((type, i) => [type, i]));
	const isPlain = (value) => typeof value === "object" && value !== null && (Object.getPrototypeOf(value) === Object.prototype || Object.getPrototypeOf(value) === null);
	/** Copies arrays and plain objects; everything else (languages among them) is shared. */
	function copyPlain(value) {
		if (Array.isArray(value)) return value.map(copyPlain);
		if (isPlain(value)) {
			const out = {};
			for (const key in value) out[key] = copyPlain(value[key]);
			return out;
		}
		return value;
	}
	/** Compares arrays and plain objects by their content; everything else by identity. */
	function samePlain(a, b) {
		if (a === b) return true;
		if (Array.isArray(a)) {
			if (!Array.isArray(b) || a.length !== b.length) return false;
			for (let i = 0; i < a.length; i++) if (!samePlain(a[i], b[i])) return false;
			return true;
		}
		if (isPlain(a) && isPlain(b)) {
			const keys = Object.keys(a);
			if (keys.length !== Object.keys(b).length) return false;
			for (const key of keys) if (!samePlain(a[key], b[key])) return false;
			return true;
		}
		return false;
	}
	/**
	* Defines a language from a tokenizer that reads one line at a time.
	*
	* \`\`\`ts
	* const ini = defineCodeLanguage({
	*   name: 'ini',
	*   token(stream) {
	*     if (stream.sol() && stream.match(/^\\s*[;#].*$/)) return 'comment'
	*     if (stream.sol() && stream.match(/^\\s*\\[[^\\]]*\\]/)) return 'keyword'
	*     if (stream.match(/^[\\w.-]+(?=\\s*=)/)) return 'property'
	*     stream.next()
	*     return null
	*   },
	* })
	* \`\`\`
	*/
	function defineCodeLanguage(spec) {
		const brackets = spec.brackets ?? "()[]{}";
		let openers = "";
		for (let i = 0; i < brackets.length; i += 2) openers += brackets[i];
		return markRaw({
			name: spec.name,
			aliases: spec.aliases ?? [],
			startState: spec.startState ?? (() => ({})),
			token: spec.token,
			blankLine: spec.blankLine,
			copyState: spec.copyState ?? copyPlain,
			sameState: spec.sameState ?? samePlain,
			comment: spec.comment ?? {},
			brackets,
			autoClose: spec.autoClose ?? openers + "'\\"",
			indentAfter: spec.indentAfter,
			languageAt: spec.languageAt ?? (() => null),
			nested: spec.nested ?? [],
			workerMode: spec.workerMode
		});
	}
	/** The language among \`languages\` named \`name\` or one of its aliases, ignoring case. */
	function languageFor(languages, name) {
		if (!name) return null;
		const key = name.trim().toLowerCase();
		return languages.find((language) => language.name.toLowerCase() === key || language.aliases.includes(key)) ?? null;
	}
	/** Reads one line from \`state\` (which it changes into the state after the line). */
	function tokenizeLine(language, text, state, tabSize = 2) {
		if (!text) {
			language.blankLine?.(state);
			return [];
		}
		if (text.length > MAX_LINE) return [];
		const out = [];
		const stream = new CodeStream(text, tabSize);
		let guard = 0;
		while (!stream.eol()) {
			stream.start = stream.pos;
			const type = language.token(stream, state);
			if (stream.pos <= stream.start) {
				stream.pos = stream.start + 1;
				push(out, stream.pos, -1);
			} else push(out, stream.pos, type ? typeIndex.get(type) ?? -1 : -1);
			if (++guard > 1e5) break;
		}
		return out;
	}
	function push(out, to, type) {
		if (out.length && out[out.length - 1] === type) out[out.length - 2] = to;
		else out.push(to, type);
	}
	// src/language/highlighter.ts
	/** Lines between the start states kept: a line read again costs at most this many. */
	const INTERVAL = 32;
	/** Lines whose tokens are kept; the rest are read again from a kept state when drawn. */
	const CACHE = 4e3;
	/**
	* Keeps the tokens of a text up to date as it changes.
	*
	* Reading goes down from the top. It keeps the state at the start of
	* every 32nd line read, and the tokens of the lines drawn lately; a line
	* whose tokens are gone is read again from the kept state above it. So a
	* text of a million lines, all read, holds some thirty thousand states
	* and a few thousand lines' tokens.
	*
	* After an edit, lines before it keep everything; reading resumes at the
	* edited line and stops as soon as a line after the edit starts in the
	* same state as before, because from there on nothing can differ. Typing
	* inside a function rereads one line; opening a comment rereads up to
	* where it closes.
	*
	* Lines are read only when asked for (the ones in view and those before
	* them); the rest wait for idle time, or come from a worker through
	* \`adopt\`, so opening a long file costs nothing up front.
	*/
	var CodeHighlighter = class {
		language;
		doc;
		tabSize;
		interval;
		cacheSize;
		/** Kept start states: \`lines[k]\` starts in \`states[k]\`; the first is line 0. */
		lines = [0];
		states;
		/** Lines above this index are read; \`tip\` is the state line \`read\` starts in. */
		read = 0;
		tip;
		/**
		* What was read past an edit, moved to where those lines are now. Once
		* reading reaches one of these lines in the same state, everything up to
		* \`oldEnd\` (which starts in \`oldTip\`) is read again for free.
		*/
		oldLines = [];
		oldStates = [];
		oldAt = 0;
		oldEnd = -1;
		oldTip;
		/** Where reading again from a kept state last got to, so going down line by line doesn't start over each time. */
		walk = null;
		/** Tokens by line index, oldest first. */
		cache = /* @__PURE__ */ new Map();
		constructor(language, doc, options = {}) {
			this.language = language;
			this.doc = doc;
			const opts = typeof options === "number" ? { tabSize: options } : options;
			this.tabSize = opts.tabSize ?? 2;
			this.interval = Math.max(1, opts.interval ?? INTERVAL);
			this.cacheSize = Math.max(1, opts.cache ?? CACHE);
			this.tip = language.startState();
			this.states = [this.tip];
		}
		/** How many lines from the top are read. */
		get frontier() {
			return this.read;
		}
		/** The text being read. */
		get text() {
			return this.doc;
		}
		/** Takes in a new text, made from the old one by \`changes\`. Without them, starts over. */
		update(doc, changes) {
			const old = this.doc;
			this.doc = doc;
			if (!changes || changes.empty) {
				if (!changes) this.reset();
				return;
			}
			const list = changes.changes;
			const first = list[0];
			const last = list[list.length - 1];
			const a = old.lineAt(first.from).number - 1;
			const b = old.lineAt(last.to).number - 1;
			const delta = doc.lineAt(changes.mapPos(last.to, 1)).number - 1 - b;
			for (const key of this.cache.keys()) if (key >= a) this.cache.delete(key);
			if (this.walk && this.walk.line > a) this.walk = null;
			const movedLines = [];
			const movedStates = [];
			let endLine = -1;
			let endTip;
			const move = (line, state) => {
				if (line > b) {
					movedLines.push(line + delta);
					movedStates.push(state);
				}
			};
			if (a < this.read) {
				if (b + 1 < this.read) {
					if (this.lines[this.keptAt(b + 1)] !== b + 1) move(b + 1, this.stateIn(old, b + 1));
				}
				for (let k = 0; k < this.lines.length; k++) move(this.lines[k], this.states[k]);
				if (this.read > b) {
					endLine = this.read + delta;
					endTip = this.tip;
				}
				const keep = this.keptAt(a) + 1;
				this.lines.length = keep;
				this.states.length = keep;
				this.read = this.lines[keep - 1];
				this.tip = this.states[keep - 1];
			} else if (this.oldEnd >= 0) {
				const lines = this.oldLines;
				if (this.oldAt < lines.length && lines[this.oldAt] <= a && a < this.oldEnd) for (let k = this.oldAt; k < lines.length && lines[k] <= a; k++) {
					movedLines.push(lines[k]);
					movedStates.push(this.oldStates[k]);
				}
				else {
					for (let k = this.oldAt; k < lines.length; k++) move(lines[k], this.oldStates[k]);
					if (this.oldEnd > b) {
						endLine = this.oldEnd + delta;
						endTip = this.oldTip;
					} else if (this.oldEnd <= a) {
						endLine = this.oldEnd;
						endTip = this.oldTip;
					}
				}
			} else return;
			if (endLine < 0 && movedLines.length) {
				endLine = movedLines.pop();
				endTip = movedStates.pop();
			}
			this.oldLines = movedLines;
			this.oldStates = movedStates;
			this.oldAt = 0;
			this.oldEnd = endLine > this.read && endLine <= doc.lines ? endLine : -1;
			this.oldTip = this.oldEnd >= 0 ? endTip : void 0;
			if (this.oldEnd < 0) this.dropOld();
		}
		reset() {
			this.tip = this.language.startState();
			this.lines = [0];
			this.states = [this.tip];
			this.read = 0;
			this.cache.clear();
			this.walk = null;
			this.dropOld();
		}
		dropOld() {
			this.oldLines = [];
			this.oldStates = [];
			this.oldAt = 0;
			this.oldEnd = -1;
			this.oldTip = void 0;
		}
		/** The index of the last kept state at or above line \`i\`. */
		keptAt(i) {
			let lo = 0;
			let hi = this.lines.length - 1;
			while (lo < hi) {
				const mid = lo + hi + 1 >> 1;
				if (this.lines[mid] <= i) lo = mid;
				else hi = mid - 1;
			}
			return lo;
		}
		/** Where to start reading line \`i\` again from: a kept state, or where the last such reading got to. */
		from(i) {
			const k = this.keptAt(i);
			const walk = this.walk;
			if (walk && walk.line <= i && walk.line >= this.lines[k]) return {
				line: walk.line,
				state: this.language.copyState(walk.state)
			};
			return {
				line: this.lines[k],
				state: this.language.copyState(this.states[k])
			};
		}
		/** The state line \`i\` starts in, read from the kept state above it in \`doc\`. */
		stateIn(doc, i) {
			if (doc !== this.doc) {
				const k = this.keptAt(i);
				const state = this.language.copyState(this.states[k]);
				for (let j = this.lines[k]; j < i; j++) tokenizeLine(this.language, doc.lineText(j + 1), state, this.tabSize);
				return state;
			}
			const start = this.from(i);
			const state = start.state;
			for (let j = start.line; j < i; j++) tokenizeLine(this.language, doc.lineText(j + 1), state, this.tabSize);
			this.walk = {
				line: i,
				state
			};
			return state;
		}
		remember(i, tokens) {
			this.cache.delete(i);
			this.cache.set(i, tokens);
			if (this.cache.size > this.cacheSize) this.cache.delete(this.cache.keys().next().value);
		}
		/** Reads the next unread line, keeping its tokens with \`keep\`. */
		step(keep) {
			const i = this.read;
			const state = this.language.copyState(this.tip);
			const tokens = tokenizeLine(this.language, this.doc.lineText(i + 1), state, this.tabSize);
			if (keep) this.remember(i, tokens);
			const next = i + 1;
			if (this.oldEnd >= 0) {
				const lines = this.oldLines;
				while (this.oldAt < lines.length && lines[this.oldAt] < next) this.oldAt++;
				if (next === this.oldEnd ? this.language.sameState(state, this.oldTip) : lines[this.oldAt] === next && this.language.sameState(state, this.oldStates[this.oldAt])) {
					if (next - this.lines[this.lines.length - 1] >= this.interval) {
						this.lines.push(next);
						this.states.push(state);
					}
					for (let k = this.oldAt; k < lines.length; k++) {
						if (lines[k] <= next) continue;
						this.lines.push(lines[k]);
						this.states.push(this.oldStates[k]);
					}
					this.read = this.oldEnd;
					this.tip = this.oldTip;
					this.dropOld();
					return;
				}
				if (next >= this.oldEnd) this.dropOld();
			}
			if (next - this.lines[this.lines.length - 1] >= this.interval) {
				this.lines.push(next);
				this.states.push(state);
			}
			this.read = next;
			this.tip = state;
		}
		/**
		* The tokens of line \`n\` (from 1), reading up to it if it takes no more
		* than \`limit\` lines; \`null\` when it would take more, so the caller
		* draws plain text and lets idle time catch up.
		*/
		line(n, limit = Infinity) {
			const i = n - 1;
			if (i < 0 || i >= this.doc.lines) return null;
			const cached = this.cache.get(i);
			if (cached) return cached;
			if (i < this.read) {
				const start = this.from(i);
				const state = start.state;
				let tokens = [];
				for (let j = start.line; j <= i; j++) {
					tokens = tokenizeLine(this.language, this.doc.lineText(j + 1), state, this.tabSize);
					this.remember(j, tokens);
				}
				this.walk = {
					line: i + 1,
					state
				};
				return tokens;
			}
			if (i - this.read > limit) return null;
			const near = i - Math.min(this.cacheSize >> 1, 256);
			while (this.read <= i) this.step(this.read >= near);
			return this.cache.get(i) ?? null;
		}
		/** The state at the start of line \`n\`, reading up to it. */
		stateAt(n) {
			const i = Math.min(Math.max(n - 1, 0), this.doc.lines - 1);
			if (i === this.read) return this.tip;
			if (i < this.read) return this.stateIn(this.doc, i);
			while (this.read < i) this.step(false);
			return this.tip;
		}
		/** The language active at the start of line \`n\`: an inner one inside a nesting language. */
		languageAt(n) {
			let language = this.language;
			let state = this.stateAt(n);
			for (let depth = 0; depth < 4; depth++) {
				const inner = language.languageAt(state);
				if (!inner) break;
				const innerState = state.inner?.state;
				language = inner;
				state = innerState;
			}
			return language;
		}
		/** Reads ahead until \`deadline\` (a \`performance.now()\` time) or line \`until\`; returns whether it read any. */
		work(deadline, until = this.doc.lines) {
			const end = Math.min(until, this.doc.lines);
			const start = this.read;
			while (this.read < end) {
				this.step(false);
				if ((this.read & 3) === 0 && performance.now() >= deadline) break;
			}
			return this.read > start;
		}
		/** Whether every line up to \`n\` is read. */
		ready(n) {
			return this.read >= Math.min(n, this.doc.lines);
		}
		/**
		* The kept start states from line \`from\` (an index) on, as
		* \`[line, state]\` pairs, ending with the line reading is at.
		*/
		checkpoints(from = 0) {
			const out = [];
			for (let k = this.keptAt(from); k < this.lines.length; k++) if (this.lines[k] >= from) out.push([this.lines[k], this.states[k]]);
			if (this.read > (out.length ? out[out.length - 1][0] : -1)) out.push([this.read, this.tip]);
			return out;
		}
		/**
		* Takes in start states read elsewhere (a worker reading the same text):
		* \`[line, state]\` pairs in order, the last one where that reading is.
		* Those past what is read here are kept as read.
		*/
		adopt(points) {
			if (!points.length) return;
			const [endLine, endState] = points[points.length - 1];
			if (endLine <= this.read || endLine > this.doc.lines) return;
			const after = this.read;
			let k = 0;
			while (k < points.length && points[k][0] <= after) k++;
			let last = this.lines[this.lines.length - 1];
			for (; k < points.length - 1; k++) {
				const [line, state] = points[k];
				if (line - last < this.interval) continue;
				this.lines.push(line);
				this.states.push(state);
				last = line;
			}
			for (const key of this.cache.keys()) if (key >= after) this.cache.delete(key);
			this.read = endLine;
			this.tip = endState;
			this.dropOld();
		}
	};
	// src/language/worker-protocol.ts
	const LANGUAGE = "$codeLanguage";
	const isLanguage = (value) => typeof value.token === "function" && typeof value.startState === "function";
	/** A state as plain data, its languages replaced by their names. */
	function encodeState(value) {
		if (typeof value !== "object" || value === null) return value;
		if (Array.isArray(value)) return value.map(encodeState);
		if (isLanguage(value)) return { [LANGUAGE]: value.name };
		const out = {};
		for (const key in value) out[key] = encodeState(value[key]);
		return out;
	}
	/** A language and every language it may hold, by name. */
	function languagesIn(language) {
		const found = /* @__PURE__ */ new Map();
		const visit = (item) => {
			if (found.has(item.name)) return;
			found.set(item.name, item);
			for (const inner of item.nested ?? []) visit(inner);
		};
		visit(language);
		return found;
	}
	// src/languages/javascript.ts
	const words = (list) => new Set(list.split(" "));
	const KEYWORDS$3 = words("as async await break case catch class const continue debugger default delete do else export extends false finally for from function get if import in instanceof let new null of return set static super switch this throw true try typeof undefined var void while with yield");
	const TS_KEYWORDS = words("abstract asserts declare enum global implements infer interface is keyof module namespace override private protected public readonly satisfies type unique");
	const TS_TYPES = words("any bigint boolean never number object string symbol unknown void");
	/** After these a \`/\` starts a regular expression, not a division. */
	const BEFORE_EXPRESSION = words("await case delete do else in instanceof new of return throw typeof void yield");
	const IDENT = /^[\\p{L}_$][\\p{L}\\p{N}_$]*/u;
	const NUMBER$1 = /^(?:0[xX][\\da-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+|(?:\\d[\\d_]*(?:\\.[\\d_]*)?|\\.\\d[\\d_]*)(?:[eE][+-]?\\d+)?)n?/;
	const KEY_COLON = /^\\s*:/;
	const CALL = /^\\s*\\(/;
	const KEY_AFTER = /^\\s*\\??:(?!:)/;
	const SOFT_KEYWORDS = words("get set from as of async");
	const AFTER_SOFT = /^\\s*[(=:,;)]/;
	const AFTER_TS_KEYWORD = /^\\s*[(=:,;.)]/;
	const OPTIONAL_CALL = /^\\s*(?:\\?\\.)?\\(/;
	const ARROW = /^\\s*=\\s*(?:async\\s*)?(?:\\([^)]*\\)|\\w+)\\s*=>/;
	const OPERATOR = "+-*/%=&|^!<>?~:";
	const isOperator = (ch) => OPERATOR.includes(ch);
	const isDigit = (ch) => ch !== void 0 && ch >= "0" && ch <= "9";
	/** The character after the stream's position, without reading past the line. */
	const after = (stream) => stream.pos + 1 < stream.string.length ? stream.string[stream.pos + 1] : void 0;
	const ahead = (stream, pattern) => !!stream.match(pattern, false);
	function readString$2(stream, quote) {
		let escaped = false;
		let ch;
		while ((ch = stream.next()) !== void 0) {
			if (ch === quote && !escaped) return;
			escaped = !escaped && ch === "\\\\";
		}
	}
	function readRegex(stream) {
		let escaped = false;
		let inClass = false;
		let ch;
		while ((ch = stream.next()) !== void 0) if (escaped) escaped = false;
		else if (ch === "\\\\") escaped = true;
		else if (ch === "[") inClass = true;
		else if (ch === "]") inClass = false;
		else if (ch === "/" && !inClass) {
			stream.match(/^[dgimsuvy]*/);
			return;
		}
	}
	const top = (state) => {
		const stack = state.stack;
		return stack.length ? stack[stack.length - 1] : void 0;
	};
	const pop = (state) => {
		state.stack = state.stack.slice(0, -1);
	};
	/** Reads a token inside a JSX tag's attributes. */
	function jsxTag(stream, state) {
		if (stream.eatSpace()) return null;
		if (stream.match("/>")) {
			pop(state);
			state.expr = false;
			return "tag";
		}
		if (stream.eat(">")) {
			state.stack = state.stack.slice(0, -1) + ">";
			return "tag";
		}
		if (stream.eat("{")) {
			state.stack += "J";
			state.expr = true;
			return "punctuation";
		}
		const quote = stream.eat(/["']/);
		if (quote) {
			readString$2(stream, quote);
			return "string";
		}
		if (stream.match(/^[\\p{L}_$][\\p{L}\\p{N}_$:.-]*/u)) return "attribute";
		if (stream.eat("=")) return "operator";
		stream.next();
		return null;
	}
	/** Reads a token among a JSX element's children. */
	function jsxChildren(stream, state) {
		if (stream.match(/^<\\/[\\p{L}\\p{N}_$:.-]*\\s*>?/u)) {
			pop(state);
			state.expr = false;
			return "tag";
		}
		if (stream.match(/^<[\\p{L}_$>]/u, false)) return openTag(stream, state);
		if (stream.eat("{")) {
			state.stack += "J";
			state.expr = true;
			return "punctuation";
		}
		stream.eatWhile((ch) => ch !== "<" && ch !== "{");
		return null;
	}
	function openTag(stream, state) {
		stream.next();
		if (stream.eat(">")) state.stack += ">";
		else {
			stream.match(/^[\\p{L}_$][\\p{L}\\p{N}_$:.-]*/u);
			state.stack += "<";
		}
		return "tag";
	}
	function templateBody(stream, state) {
		if (stream.eat("\`")) {
			pop(state);
			state.expr = false;
			return "string";
		}
		if (stream.match("\${")) {
			state.stack += "$";
			state.expr = true;
			return "punctuation";
		}
		let escaped = false;
		while (!stream.eol()) {
			const ch = stream.peek();
			if (!escaped && (ch === "\`" || ch === "$" && stream.string[stream.pos + 1] === "{")) break;
			escaped = !escaped && ch === "\\\\";
			stream.next();
		}
		return "string";
	}
	function code(stream, state, options) {
		if (stream.eatSpace()) return null;
		const ch = stream.peek();
		const dot = state.dot;
		const key = state.key || stream.sol() && top(state) === "{";
		state.dot = false;
		state.key = false;
		if (ch === "/") {
			if (stream.match("//")) {
				stream.skipToEnd();
				return "comment";
			}
			if (stream.match("/*")) {
				state.comment = !stream.skipTo("*/");
				if (!state.comment) stream.pos += 2;
				else stream.skipToEnd();
				return "comment";
			}
			if (state.expr) {
				stream.next();
				readRegex(stream);
				state.expr = false;
				return "string";
			}
		}
		if (ch === "\\"" || ch === "'") {
			stream.next();
			readString$2(stream, ch);
			const isKey = key && !!stream.match(KEY_COLON, false);
			state.expr = false;
			return isKey ? "property" : "string";
		}
		if (ch === "\`") {
			stream.next();
			state.stack += "\`";
			return "string";
		}
		if (isDigit(ch) || ch === "." && isDigit(after(stream))) {
			if (stream.match(NUMBER$1)) {
				state.expr = false;
				return "number";
			}
		}
		if (options.jsx && ch === "<" && state.expr && stream.match(/^<[\\p{L}_$>]/u, false)) return openTag(stream, state);
		const word = stream.match(IDENT);
		if (word) {
			const name = word[0];
			state.expr = BEFORE_EXPRESSION.has(name);
			if (dot) return ahead(stream, CALL) ? "function" : "property";
			if (key && ahead(stream, KEY_AFTER)) return "property";
			if (KEYWORDS$3.has(name)) {
				if (SOFT_KEYWORDS.has(name) && ahead(stream, AFTER_SOFT)) return ahead(stream, CALL) ? "function" : "variable";
				return "keyword";
			}
			if (options.typescript) {
				if (TS_TYPES.has(name)) return "type";
				if (TS_KEYWORDS.has(name) && !ahead(stream, AFTER_TS_KEYWORD)) return "keyword";
			}
			if (ahead(stream, OPTIONAL_CALL) || ahead(stream, ARROW)) return "function";
			if (name.charCodeAt(0) >= 65 && name.charCodeAt(0) <= 90) return "type";
			return "variable";
		}
		if (ch === "#") {
			stream.next();
			if (stream.match(IDENT)) {
				state.expr = false;
				return "property";
			}
			return "meta";
		}
		if (ch === "@") {
			stream.next();
			stream.match(/^[\\p{L}_$][\\p{L}\\p{N}_$.]*/u);
			return "meta";
		}
		stream.next();
		if (ch === "{") {
			state.stack += "{";
			state.expr = true;
			state.key = true;
			return "punctuation";
		}
		if (ch === "}") {
			const t = top(state);
			if (t === "{" || t === "$" || t === "J") pop(state);
			state.expr = false;
			return "punctuation";
		}
		if (ch === "(" || ch === "[") {
			state.expr = true;
			return "punctuation";
		}
		if (ch === ")" || ch === "]") {
			state.expr = false;
			return "punctuation";
		}
		if (ch === "," || ch === ";") {
			state.expr = true;
			state.key = top(state) === "{";
			return "punctuation";
		}
		if (ch === ".") {
			if (stream.match("..")) {
				state.expr = true;
				return "operator";
			}
			state.dot = true;
			return "punctuation";
		}
		if (ch === "?" && stream.peek() === "." && !isDigit(after(stream))) {
			stream.next();
			state.dot = true;
			return "operator";
		}
		if (OPERATOR.includes(ch)) {
			stream.eatWhile(isOperator);
			const op = stream.current();
			state.expr = op !== "++" && op !== "--";
			return "operator";
		}
		state.expr = false;
		return null;
	}
	/** Makes a JavaScript-family language: plain, TypeScript, JSX or TSX. */
	function createJavaScript(name, aliases, options = {}) {
		return defineCodeLanguage({
			name,
			aliases,
			startState: () => ({
				stack: "",
				comment: false,
				expr: true,
				dot: false,
				key: false
			}),
			copyState: (state) => ({ ...state }),
			sameState: (a, b) => a.stack === b.stack && a.comment === b.comment && a.expr === b.expr && a.dot === b.dot && a.key === b.key,
			token(stream, state) {
				if (state.comment) {
					if (stream.skipTo("*/")) {
						stream.pos += 2;
						state.comment = false;
					} else stream.skipToEnd();
					return "comment";
				}
				const t = top(state);
				if (t === "\`") return templateBody(stream, state);
				if (t === "<") return jsxTag(stream, state);
				if (t === ">") return jsxChildren(stream, state);
				return code(stream, state, options);
			},
			comment: {
				line: "//",
				block: ["/*", "*/"]
			},
			autoClose: "([{'\\"\`"
		});
	}
	const javascript = createJavaScript("javascript", [
		"js",
		"mjs",
		"cjs"
	]);
	const typescript = createJavaScript("typescript", [
		"ts",
		"mts",
		"cts"
	], { typescript: true });
	const jsx = createJavaScript("jsx", [], { jsx: true });
	const tsx = createJavaScript("tsx", [], {
		typescript: true,
		jsx: true
	});
	// src/languages/css.ts
	/**
	* Whether a name at the cursor inside a block is a property: \`name:\` with
	* a \`;\`, a \`}\` or the line's end before any \`{\` (\`a:hover {\` is a nested
	* selector).
	*/
	const isProperty = (stream) => !!stream.match(/^[\\w-]+\\s*:(?!:)[^{;}]*(?:[;}]|$)/, false);
	function readString$1(stream, quote) {
		let escaped = false;
		let ch;
		while ((ch = stream.next()) !== void 0) {
			if (ch === quote && !escaped) return;
			escaped = !escaped && ch === "\\\\";
		}
	}
	/** Makes CSS or a nesting dialect such as SCSS (\`//\` comments, \`$\` variables). */
	function createCss(name, aliases, scss = false) {
		return defineCodeLanguage({
			name,
			aliases,
			startState: () => ({
				comment: false,
				depth: 0,
				value: false,
				parens: 0,
				at: false
			}),
			copyState: (state) => ({ ...state }),
			sameState: (a, b) => a.comment === b.comment && a.depth === b.depth && a.value === b.value && a.parens === b.parens && a.at === b.at,
			token(stream, state) {
				if (state.comment || stream.match("/*")) {
					state.comment = !stream.skipTo("*/");
					if (state.comment) stream.skipToEnd();
					else stream.pos += 2;
					return "comment";
				}
				if (stream.eatSpace()) return null;
				if (scss && stream.match("//")) {
					stream.skipToEnd();
					return "comment";
				}
				const ch = stream.peek();
				if (ch === "\\"" || ch === "'") {
					stream.next();
					readString$1(stream, ch);
					return "string";
				}
				if (ch === "@") {
					stream.next();
					stream.match(/^[\\w-]+/);
					state.at = true;
					return "keyword";
				}
				if (ch === "{") {
					stream.next();
					state.depth++;
					state.value = false;
					state.at = false;
					return "punctuation";
				}
				if (ch === "}") {
					stream.next();
					state.depth = Math.max(0, state.depth - 1);
					state.value = false;
					return "punctuation";
				}
				if (ch === ";") {
					stream.next();
					state.value = false;
					state.at = false;
					return "punctuation";
				}
				if (ch === "(") {
					stream.next();
					state.parens++;
					return "punctuation";
				}
				if (ch === ")") {
					stream.next();
					state.parens = Math.max(0, state.parens - 1);
					return "punctuation";
				}
				if (stream.match(/^--[\\w-]*/) || scss && stream.match(/^\\$[\\w-]+/)) {
					if (!state.value && stream.match(/^\\s*:/, false)) return "property";
					return "variable";
				}
				if (state.value || state.at || state.parens) {
					if (stream.match(/^#[\\da-fA-F]{3,8}\\b/)) return "number";
					if (stream.match(/^[+-]?(?:\\d+\\.?\\d*|\\.\\d+)(?:e[+-]?\\d+)?(?:%|[a-zA-Z]+)?/)) return "number";
					if (stream.match("!important")) return "keyword";
					if (stream.match(/^[\\w-]+(?=\\()/)) return "function";
					if (stream.match(/^[\\w-]+/)) {
						if (state.at && /^(?:and|or|not|only|screen|print|all)$/.test(stream.current())) return "keyword";
						return state.value ? "variable" : state.at ? "variable" : "property";
					}
				} else {
					if (state.depth > 0 && isProperty(stream)) {
						stream.match(/^[\\w-]+/);
						return "property";
					}
					if (stream.match(/^[.#][\\w-]+/)) return "type";
					if (stream.match(/^::?[\\w-]+/)) return "keyword";
					if (stream.match(/^\\[[^\\]]*\\]?/)) return "attribute";
					if (stream.match(/^[a-zA-Z][\\w-]*/) || stream.eat("*")) return "tag";
					if (scss && stream.eat("&")) return "keyword";
				}
				if (ch === ":") {
					stream.next();
					if (state.depth > 0 && !state.at) state.value = true;
					return "punctuation";
				}
				if (stream.eat(/[,>+~/*=]/)) return "operator";
				stream.next();
				return null;
			},
			comment: scss ? {
				line: "//",
				block: ["/*", "*/"]
			} : { block: ["/*", "*/"] },
			autoClose: "([{'\\""
		});
	}
	const css = createCss("css", []);
	const scss = createCss("scss", ["less", "postcss"], true);
	// src/languages/json.ts
	/** JSON, also with comments and trailing commas as in \`tsconfig.json\`. */
	const json = defineCodeLanguage({
		name: "json",
		aliases: ["jsonc", "json5"],
		startState: () => ({ comment: false }),
		copyState: (state) => ({ ...state }),
		sameState: (a, b) => a.comment === b.comment,
		token(stream, state) {
			if (state.comment || stream.match("/*")) {
				state.comment = !stream.skipTo("*/");
				if (state.comment) stream.skipToEnd();
				else stream.pos += 2;
				return "comment";
			}
			if (stream.eatSpace()) return null;
			if (stream.match("//")) {
				stream.skipToEnd();
				return "comment";
			}
			if (stream.eat("\\"")) {
				let escaped = false;
				let ch;
				while ((ch = stream.next()) !== void 0) {
					if (ch === "\\"" && !escaped) break;
					escaped = !escaped && ch === "\\\\";
				}
				return stream.match(/^\\s*:/, false) ? "property" : "string";
			}
			if (stream.match(/^-?(?:0|[1-9]\\d*)(?:\\.\\d+)?(?:[eE][+-]?\\d+)?/)) return "number";
			if (stream.match(/^(?:true|false|null)\\b/)) return "keyword";
			if (stream.eat(/[{}[\\],:]/)) return "punctuation";
			stream.eatWhile(/[^\\s{}[\\],:"]/);
			return "invalid";
		},
		comment: {
			line: "//",
			block: ["/*", "*/"]
		},
		autoClose: "[{\\""
	});
	// src/languages/html.ts
	const SCRIPT_TYPES = /^(?:|module|text\\/javascript|application\\/javascript|js|ts|typescript)$/;
	function scriptLanguage(lang) {
		return /^(?:ts|typescript|tsx)$/.test(lang) ? typescript : javascript;
	}
	function styleLanguage(lang) {
		return /^(?:scss|sass|less|postcss)$/.test(lang) ? scss : css;
	}
	/** Whether an attribute's value is an expression in a Vue template. */
	const isDirective = (attr) => /^(?:v-[\\w-]+|[:@#][^=]*)/.test(attr);
	function enter(state, language, end, block) {
		state.inner = {
			language,
			state: language.startState(),
			end,
			block
		};
	}
	let lastLine = "";
	let lastLowered = "";
	/** The line in lower case, made once for all the tokens read from it. */
	function lowered(line) {
		if (line !== lastLine) {
			lastLine = line;
			lastLowered = line.toLowerCase();
		}
		return lastLowered;
	}
	/** Reads one token of the inner language, stopping where it ends. */
	function inner(stream, state) {
		const at = state.inner;
		const found = at.end.startsWith("<") ? lowered(stream.string).indexOf(at.end, stream.pos) : stream.string.indexOf(at.end, stream.pos);
		const index = found < 0 ? -1 : found - stream.pos;
		if (index === 0) {
			state.inner = null;
			return;
		}
		const end = stream.end;
		if (index > 0) stream.end = stream.pos + index;
		const type = at.language.token(stream, at.state);
		stream.end = end;
		if (stream.pos === stream.start) stream.next();
		return type;
	}
	function tag(stream, state, options) {
		if (stream.eatSpace()) return null;
		if (stream.match("/>") || stream.eat(">")) {
			const name = state.tag;
			state.in = "text";
			if (stream.current() === ">") {
				if (name === "script" && SCRIPT_TYPES.test(state.lang)) enter(state, scriptLanguage(state.lang), "<\\/script", true);
				else if (name === "style") enter(state, styleLanguage(state.lang), "</style", true);
			}
			state.lang = "";
			return "tag";
		}
		if (stream.eat("=")) return "operator";
		const quote = stream.eat(/["']/);
		if (quote) {
			if (options.vue && isDirective(state.attr)) {
				enter(state, typescript, quote, false);
				return "string";
			}
			return attrValue(stream, state, quote);
		}
		const name = stream.match(/^[^\\s=>/"']+/);
		if (name) {
			state.attr = name[0].toLowerCase();
			return "attribute";
		}
		stream.next();
		return null;
	}
	/** Reads an attribute value up to its closing quote, which may be on a later line. */
	function attrValue(stream, state, quote) {
		const close = stream.string.indexOf(quote, stream.pos);
		const value = stream.string.slice(stream.pos, close < 0 ? void 0 : close);
		if (state.attr === "lang" || state.attr === "type") state.lang += value.trim().toLowerCase();
		if (close < 0) {
			stream.skipToEnd();
			state.quote = quote;
		} else {
			stream.pos = close + 1;
			state.quote = "";
		}
		return "string";
	}
	function text(stream, state, options) {
		if (stream.match("<!--")) {
			state.comment = true;
			return comment(stream, state);
		}
		if (stream.match(/^<![^>]*>?/)) return "meta";
		if (stream.match(/^<\\/[\\w:-]*\\s*>?/)) return "tag";
		const open = stream.match(/^<([a-zA-Z][\\w:.-]*)/);
		if (open) {
			state.in = "tag";
			state.tag = open[1].toLowerCase();
			state.attr = "";
			state.lang = "";
			return "tag";
		}
		if (options.vue && stream.match("{{")) {
			enter(state, typescript, "}}", false);
			return "punctuation";
		}
		if (stream.match(/^&(?:#\\d+|#x[\\da-fA-F]+|[a-zA-Z]\\w*);/)) return "meta";
		stream.next();
		stream.eatWhile(options.vue ? /[^<&{]/ : /[^<&]/);
		return null;
	}
	function comment(stream, state) {
		if (stream.skipTo("-->")) {
			stream.pos += 3;
			state.comment = false;
		} else stream.skipToEnd();
		return "comment";
	}
	/** Makes HTML, or a Vue single-file component. */
	function createHtml(name, aliases, options = {}) {
		return defineCodeLanguage({
			name,
			aliases,
			nested: [
				javascript,
				typescript,
				css,
				scss
			],
			startState: () => ({
				in: "text",
				tag: "",
				attr: "",
				lang: "",
				comment: false,
				quote: "",
				inner: null
			}),
			copyState: (state) => ({
				...state,
				inner: state.inner && {
					...state.inner,
					state: state.inner.language.copyState(state.inner.state)
				}
			}),
			sameState: (a, b) => a.in === b.in && a.tag === b.tag && a.attr === b.attr && a.lang === b.lang && a.comment === b.comment && a.quote === b.quote && (a.inner === b.inner || !!a.inner && !!b.inner && a.inner.language === b.inner.language && a.inner.end === b.inner.end && a.inner.language.sameState(a.inner.state, b.inner.state)),
			token(stream, state) {
				if (state.inner) {
					const type = inner(stream, state);
					if (type !== void 0) return type;
					if (stream.match("}}")) return "punctuation";
					if (stream.eat(/["']/)) return "string";
				}
				if (state.comment) return comment(stream, state);
				if (state.quote) return attrValue(stream, state, state.quote);
				return state.in === "tag" ? tag(stream, state, options) : text(stream, state, options);
			},
			comment: { block: ["<!--", "-->"] },
			autoClose: "([{\\"'",
			indentAfter: /<(?!\\/|!|(?:area|base|br|col|embed|hr|img|input|link|meta|source|track|wbr)\\b)[\\w:-]+(?:\\s[^<>]*)?(?<!\\/)>\\s*$/i,
			languageAt: (state) => state.inner?.block ? state.inner.language : null
		});
	}
	const html = createHtml("html", [
		"htm",
		"xml",
		"svg"
	]);
	const vue = createHtml("vue", [], { vue: true });
	// src/languages/markdown.ts
	function inline(stream) {
		if (stream.match(/^\\\\[\\\\\`*_{}[\\]()#+\\-.!|<>~]/)) return null;
		if (stream.match(/^(\`+)[^\`]*?\\1/) || stream.match(/^\`+/)) return "string";
		if (stream.match(/^(\\*\\*|__)(?=\\S)[^]*?\\S\\1/)) return "strong";
		if (stream.match(/^([*_])(?=\\S)[^*_]*?\\S\\1/)) return "emphasis";
		if (stream.match(/^~~(?=\\S)[^~]*?\\S~~/)) return "meta";
		if (stream.match(/^!?\\[[^\\]]*\\](?:\\([^)]*\\)|\\[[^\\]]*\\])?/)) return "link";
		if (stream.match(/^<(?:https?:\\/\\/|mailto:)[^>]+>/)) return "link";
		if (stream.match(/^<\\/?[a-zA-Z][^>]*>/)) return "tag";
		stream.next();
		stream.eatWhile(/[^\\\\\`*_[!<~]/);
		return null;
	}
	/** Makes Markdown; \`languages\` lists the languages its fenced code is highlighted with. */
	function createMarkdown(options = {}) {
		const languages = options.languages ?? [];
		return defineCodeLanguage({
			name: "markdown",
			aliases: ["md"],
			nested: languages,
			startState: () => ({
				fence: "",
				inner: null
			}),
			copyState: (state) => ({
				fence: state.fence,
				inner: state.inner && {
					language: state.inner.language,
					state: state.inner.language.copyState(state.inner.state)
				}
			}),
			sameState: (a, b) => a.fence === b.fence && (a.inner === b.inner || !!a.inner && !!b.inner && a.inner.language === b.inner.language && a.inner.language.sameState(a.inner.state, b.inner.state)),
			token(stream, state) {
				if (state.fence) {
					if (stream.pos === 0) {
						const close = stream.match(/^\\s{0,3}(\`{3,}|~{3,})\\s*$/, false);
						if (close && close[1].startsWith(state.fence)) {
							stream.skipToEnd();
							state.fence = "";
							state.inner = null;
							return "meta";
						}
					}
					if (!state.inner) {
						stream.skipToEnd();
						return "string";
					}
					return state.inner.language.token(stream, state.inner.state);
				}
				if (stream.pos === 0) {
					const fence = stream.match(/^\\s{0,3}(\`{3,}|~{3,})\\s*([\\w+#.-]*)/);
					if (fence) {
						state.fence = fence[1];
						const language = languageFor(languages, fence[2]);
						state.inner = language && {
							language,
							state: language.startState()
						};
						stream.skipToEnd();
						return "meta";
					}
					if (stream.match(/^\\s{0,3}#{1,6}(?:\\s|$)/)) {
						stream.skipToEnd();
						return "heading";
					}
					if (stream.match(/^\\s{0,3}([-*_])(?:\\s*\\1){2,}\\s*$/)) return "meta";
					if (stream.match(/^\\s*>\\s?/)) return "meta";
					if (stream.match(/^\\s*(?:[-*+]|\\d+[.)])(?:\\s+\\[[ xX]\\])?(?=\\s)/)) return "keyword";
				}
				return inline(stream);
			},
			comment: { block: ["<!--", "-->"] },
			autoClose: "([{\`\\"",
			languageAt: (state) => state.inner?.language ?? null
		});
	}
	const markdown = createMarkdown();
	// src/languages/python.ts
	const KEYWORDS$2 = new Set("and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield match case type".split(" "));
	const CONSTANTS = /* @__PURE__ */ new Set([
		"True",
		"False",
		"None",
		"Ellipsis",
		"NotImplemented"
	]);
	const BUILTIN_TYPES = new Set("int float complex str bytes bytearray bool list tuple dict set frozenset object type range memoryview Exception".split(" "));
	/** Reads a string from its quotes to their end, or to the line's end; returns whether it closed. */
	function readString(stream, quote, raw) {
		while (!stream.eol()) {
			if (stream.match(quote)) return true;
			if (stream.next() === "\\\\" && !raw) stream.next();
		}
		return quote.length === 1;
	}
	/** Python 3, with type hints, decorators and f-strings. */
	const python = defineCodeLanguage({
		name: "python",
		aliases: [
			"py",
			"py3",
			"pyi"
		],
		startState: () => ({
			string: null,
			define: null
		}),
		copyState: (state) => ({ ...state }),
		sameState: (a, b) => a.string === b.string && a.define === b.define,
		token(stream, state) {
			if (state.string) {
				if (readString(stream, state.string, false)) state.string = null;
				return "string";
			}
			if (stream.eatSpace()) return null;
			if (stream.eat("#")) {
				stream.skipToEnd();
				return "comment";
			}
			const quoted = stream.match(/^([rRbBfFuU]{0,2})("""|'''|"|')/);
			if (quoted) {
				const quote = quoted[2];
				if (!readString(stream, quote, /r/i.test(quoted[1]))) state.string = quote;
				state.define = null;
				return "string";
			}
			if (stream.sol() && stream.match(/^@[\\w.]+/)) return "meta";
			if (stream.match(/^(?:0[xX][\\da-fA-F_]+|0[oO][0-7_]+|0[bB][01_]+)/)) return "number";
			if (stream.match(/^(?:\\d[\\d_]*\\.?[\\d_]*|\\.\\d[\\d_]*)(?:[eE][+-]?\\d+)?[jJ]?/)) return "number";
			const word = stream.match(/^[\\p{L}_][\\p{L}\\p{N}_]*/u);
			if (word) {
				const name = word[0];
				if (state.define) {
					const kind = state.define;
					state.define = null;
					return kind === "def" ? "function" : "type";
				}
				if (KEYWORDS$2.has(name)) {
					if ((name === "match" || name === "case" || name === "type") && !atStatement(stream)) return stream.match(/^\\s*\\(/, false) ? "function" : "variable";
					if (name === "def" || name === "class") state.define = name;
					return "keyword";
				}
				if (CONSTANTS.has(name)) return "keyword";
				if (name === "self" || name === "cls") return "variable";
				if (stream.match(/^\\s*\\(/, false)) return "function";
				if (BUILTIN_TYPES.has(name) || /^[A-Z][a-z]/.test(name)) return "type";
				if (stream.string.slice(0, stream.start).trimEnd().endsWith(".")) return "property";
				return "variable";
			}
			if (stream.match(/^(?:\\*\\*=?|\\/\\/=?|->|:=|<<=?|>>=?|[-+*/%@&|^~<>!=]=?)/)) return "operator";
			if (stream.eat(/[()[\\]{},:;.]/)) return "punctuation";
			stream.next();
			return null;
		},
		comment: { line: "#" },
		indentAfter: /:\\s*(?:#.*)?$/
	});
	/** Whether the word just read starts a statement and is followed by more, as \`match x:\` is. */
	function atStatement(stream) {
		return /^\\s*$/.test(stream.string.slice(0, stream.start)) && /^\\s+[^\\s=:.(,)]/.test(stream.rest());
	}
	// src/languages/shell.ts
	const KEYWORDS$1 = new Set("if then else elif fi for while until do done case esac in function select time coproc".split(" "));
	/** Keywords after which a command comes. */
	const BEFORE_COMMAND = /* @__PURE__ */ new Set([
		"if",
		"then",
		"else",
		"elif",
		"do",
		"while",
		"until",
		"time"
	]);
	const BUILTINS = new Set("echo printf read cd pwd export local readonly return exit set unset shift source eval exec trap test declare alias let true false".split(" "));
	/** Reads a \`$name\`, \`\${…}\` or \`$(…)\`; returns whether there was one. */
	function readVariable(stream) {
		if (stream.match(/^\\$(?:[\\w@*#?$!-]|\\{[^}]*\\}?)/)) {
			stream.match(/^\\w*/);
			return true;
		}
		return false;
	}
	/** Reads a double-quoted string up to its end or a \`$\`; returns whether it closed. */
	function readDouble(stream) {
		while (!stream.eol()) {
			const ch = stream.peek();
			if (ch === "$" && stream.match(/^\\$[\\w{@*#?!-]/, false)) return false;
			stream.next();
			if (ch === "\\\\") stream.next();
			else if (ch === "\\"") return true;
		}
		return false;
	}
	/** Shell scripts: Bash, sh and Zsh. */
	const shell = defineCodeLanguage({
		name: "shell",
		aliases: [
			"sh",
			"bash",
			"zsh",
			"shellscript"
		],
		startState: () => ({
			quote: null,
			command: true,
			heredoc: null
		}),
		copyState: (state) => ({ ...state }),
		sameState: (a, b) => a.quote === b.quote && a.command === b.command && a.heredoc === b.heredoc,
		blankLine(state) {
			if (!state.quote && !state.heredoc) state.command = true;
		},
		token(stream, state) {
			if (stream.pos === 0 && !state.quote) {
				if (state.heredoc) {
					if (stream.string.trim() === state.heredoc) {
						stream.skipToEnd();
						state.heredoc = null;
						state.command = true;
						return "string";
					}
					stream.skipToEnd();
					return "string";
				}
				if (!stream.string.trimEnd().endsWith("\\\\")) state.command = true;
			}
			if (state.quote === "'") {
				if (stream.skipTo("'")) {
					stream.next();
					state.quote = null;
				} else stream.skipToEnd();
				return "string";
			}
			if (state.quote === "\\"") {
				if (readVariable(stream)) return "variable";
				if (readDouble(stream)) state.quote = null;
				return "string";
			}
			if (stream.eatSpace()) return null;
			const ch = stream.peek();
			if (ch === "#" && (stream.pos === 0 || /\\s/.test(stream.string[stream.pos - 1]))) {
				stream.skipToEnd();
				return "comment";
			}
			if (ch === "'") {
				stream.next();
				if (stream.skipTo("'")) stream.next();
				else {
					stream.skipToEnd();
					state.quote = "'";
				}
				state.command = false;
				return "string";
			}
			if (ch === "\\"") {
				stream.next();
				state.quote = readDouble(stream) ? null : "\\"";
				state.command = false;
				return "string";
			}
			if (ch === "$") {
				if (stream.match("$(")) {
					state.command = true;
					return "punctuation";
				}
				if (readVariable(stream)) {
					state.command = false;
					return "variable";
				}
			}
			const heredoc = stream.match(/^<<-?\\s*(['"]?)(\\w+)\\1/);
			if (heredoc) {
				state.heredoc = heredoc[2];
				return "operator";
			}
			if (stream.match(/^(?:&&|\\|\\||;;|[|;&])/)) {
				state.command = true;
				return "operator";
			}
			if (stream.match(/^(?:\\d?>>?|<|&>)/)) return "operator";
			if (stream.eat(/[(){}[\\]]/)) {
				state.command = ch === "(" || ch === "{";
				if (ch === "[" || ch === "]") stream.eat(ch);
				return "punctuation";
			}
			if (state.command && stream.match(/^[A-Za-z_]\\w*(?==)/)) return "variable";
			if (stream.eat("=")) return "operator";
			const word = stream.match(/^[^\\s|;&<>()"'$\`=]+/);
			if (word) {
				const text = word[0];
				if (KEYWORDS$1.has(text) && (state.command || text === "in" || text === "do")) {
					state.command = BEFORE_COMMAND.has(text);
					return "keyword";
				}
				if (state.command) {
					state.command = false;
					return BUILTINS.has(text) ? "keyword" : "function";
				}
				if (/^--?[\\w-]/.test(text)) return "attribute";
				if (/^\\d+$/.test(text)) return "number";
				return null;
			}
			stream.next();
			return null;
		},
		comment: { line: "#" },
		brackets: "()[]{}",
		indentAfter: /(?:\\bthen|\\bdo|\\{|\\bin)\\s*(?:#.*)?$/
	});
	// src/languages/sql.ts
	const KEYWORDS = new Set(\`select from where and or not in is null like ilike between exists as on join inner left right full outer cross natural using
group by order having limit offset fetch first next rows only union all intersect except distinct case when then else end
insert into values update set delete returning create table view index unique primary key foreign references constraint default
check alter add drop column rename to if truncate with recursive begin commit rollback transaction grant revoke
asc desc nulls last over partition window filter cascade materialized temporary temp replace conflict do nothing true false\`.split(/\\s+/).filter(Boolean));
	const TYPES = new Set(\`int integer smallint bigint serial bigserial decimal numeric real float double precision char varchar text
boolean bool date time timestamp timestamptz interval json jsonb uuid bytea blob\`.split(/\\s+/));
	/** Reads a quoted run up to its closing quote (doubled quotes stay inside); returns whether it closed. */
	function readQuoted(stream, quote) {
		let ch;
		while ((ch = stream.next()) !== void 0) {
			if (ch === quote) {
				if (stream.eat(quote)) continue;
				return true;
			}
			if (ch === "\\\\" && quote === "'") stream.next();
		}
		return false;
	}
	/** SQL, the parts most dialects share (PostgreSQL, MySQL, SQLite). Keywords in any case. */
	const sql = defineCodeLanguage({
		name: "sql",
		aliases: [
			"postgres",
			"postgresql",
			"pgsql",
			"mysql",
			"sqlite",
			"plsql"
		],
		startState: () => ({
			comment: false,
			quote: null
		}),
		copyState: (state) => ({ ...state }),
		sameState: (a, b) => a.comment === b.comment && a.quote === b.quote,
		token(stream, state) {
			if (state.comment || stream.match("/*")) {
				state.comment = !stream.skipTo("*/");
				if (state.comment) stream.skipToEnd();
				else stream.pos += 2;
				return "comment";
			}
			if (state.quote) {
				const quote = state.quote;
				if (readQuoted(stream, quote)) state.quote = null;
				return quote === "'" ? "string" : "variable";
			}
			if (stream.eatSpace()) return null;
			if (stream.match("--") || stream.match("#")) {
				stream.skipToEnd();
				return "comment";
			}
			const ch = stream.peek();
			if (ch === "'" || ch === "\\"" || ch === "\`") {
				stream.next();
				if (!readQuoted(stream, ch)) state.quote = ch;
				return ch === "'" ? "string" : "variable";
			}
			if (stream.match(/^[eEnNxXbB]'/)) {
				if (!readQuoted(stream, "'")) state.quote = "'";
				return "string";
			}
			if (stream.match(/^(?:\\d+\\.?\\d*|\\.\\d+)(?:[eE][+-]?\\d+)?/)) return "number";
			if (stream.match(/^(?:\\$\\d+|[:@][A-Za-z_]\\w*|\\?)/)) return "variable";
			const word = stream.match(/^[\\p{L}_][\\p{L}\\p{N}_$]*/u);
			if (word) {
				const lower = word[0].toLowerCase();
				if (stream.string[stream.start - 1] === ".") return "property";
				if (KEYWORDS.has(lower)) return "keyword";
				if (TYPES.has(lower)) return "type";
				if (stream.match(/^\\s*\\(/, false)) return "function";
				return "variable";
			}
			if (stream.match(/^(?:::|<>|!=|<=|>=|\\|\\||->>?|[-+*/%<>=~^|&])/)) return "operator";
			if (stream.eat(/[(),;.[\\]]/)) return "punctuation";
			stream.next();
			return null;
		},
		comment: {
			line: "--",
			block: ["/*", "*/"]
		},
		brackets: "()[]",
		autoClose: "(['\\"\`"
	});
	// src/languages/yaml.ts
	const SCALAR = /^(?:true|false|yes|no|on|off|null|~)$/i;
	const NUMBER = /^[-+]?(?:\\d[\\d_]*(?:\\.\\d*)?(?:[eE][-+]?\\d+)?|\\.\\d+|0x[\\da-fA-F]+|0o[0-7]+|\\.inf|\\.nan)$/i;
	/** YAML, as in configuration files and front matter. */
	const yaml = defineCodeLanguage({
		name: "yaml",
		aliases: ["yml"],
		startState: () => ({
			block: -1,
			quote: null,
			flow: 0
		}),
		copyState: (state) => ({ ...state }),
		sameState: (a, b) => a.block === b.block && a.quote === b.quote && a.flow === b.flow,
		token(stream, state) {
			if (stream.pos === 0 && state.block >= 0) {
				if (stream.indentation() > state.block || !stream.string.trim()) {
					stream.skipToEnd();
					return "string";
				}
				state.block = -1;
			}
			if (state.quote) {
				const quote = state.quote;
				while (!stream.eol()) {
					const ch = stream.next();
					if (ch === "\\\\" && quote === "\\"") stream.next();
					else if (ch === quote) {
						if (quote === "'" && stream.eat("'")) continue;
						state.quote = null;
						break;
					}
				}
				return "string";
			}
			if (stream.pos === 0 && stream.match(/^(?:---|\\.\\.\\.)(?=\\s|$)/)) return "meta";
			if (stream.eatSpace()) return null;
			const ch = stream.peek();
			if (ch === "#" && (stream.pos === 0 || /\\s/.test(stream.string[stream.pos - 1]))) {
				stream.skipToEnd();
				return "comment";
			}
			if (ch === "\\"" || ch === "'") {
				stream.next();
				state.quote = ch;
				const type = yaml.token(stream, state) ?? "string";
				return stream.match(/^\\s*:(?=\\s|$)/, false) ? "property" : type;
			}
			if (stream.match(/^-(?=\\s|$)/)) return "punctuation";
			if (stream.match(/^[&*][^\\s,[\\]{}]+/)) return "variable";
			if (stream.match(/^!{1,2}[^\\s,[\\]{}]*/)) return "meta";
			if (stream.match(/^[|>][-+]?\\d?(?=\\s*(?:#.*)?$)/)) {
				state.block = stream.indentation();
				return "operator";
			}
			if (stream.eat(/[[{]/)) {
				state.flow++;
				return "punctuation";
			}
			if (stream.eat(/[\\]}]/)) {
				state.flow = Math.max(0, state.flow - 1);
				return "punctuation";
			}
			if (stream.eat(",") && state.flow) return "punctuation";
			if (stream.match(/^:(?=\\s|$)/) || state.flow && stream.eat(":")) return "punctuation";
			if (stream.match(/^[^\\s#,[\\]{}:][^#,[\\]{}]*?(?=\\s*:(?:\\s|$))/)) return "property";
			const value = stream.match(state.flow ? /^[^,[\\]{}#]+?(?=\\s*(?:[,\\]}]|#|$))/ : /^.+?(?=\\s+#|\\s*$)/);
			if (value) {
				const text = value[0].trim();
				if (SCALAR.test(text)) return "keyword";
				if (NUMBER.test(text)) return "number";
				return "string";
			}
			stream.next();
			return null;
		},
		comment: { line: "#" },
		brackets: "[]{}",
		autoClose: "[{'\\"",
		indentAfter: /:\\s*(?:[|>][-+]?\\d?)?\\s*(?:#.*)?$/
	});
	// src/worker/index.ts
	/** How long each piece of work runs before yielding to handle cancel/preempt messages (ms). */
	const SLICE = 16;
	/**
	* Reads code and computes diffs in a worker for \`DouCodeEditor\` and
	* \`DouCodeDiff\`'s \`worker\`, so syntax highlighting and large diffs stay off
	* the main thread. Call it in the worker's own module with the languages the
	* editors use, or with a \`resolve\` callback to lazy-load grammars (such as
	* Shiki) on demand:
	*
	* \`\`\`ts
	* // code-worker.ts
	* import { css, serveCodeHighlighting, typescript } from '@dou-ui/code/worker'
	*
	* serveCodeHighlighting([typescript, css])
	* \`\`\`
	*
	* Languages with plain-data states send state checkpoints; languages with
	* non-serializable states (such as Shiki's \`StateStack\`) automatically keep
	* their state in the worker and return flat per-line token arrays.
	*/
	function serveCodeHighlighting(languagesOrOptions, scope = globalThis) {
		const options = Array.isArray(languagesOrOptions) ? { languages: languagesOrOptions } : languagesOrOptions;
		const known = /* @__PURE__ */ new Map();
		const register = (language) => {
			for (const [name, item] of languagesIn(language)) if (!known.has(name)) known.set(name, item);
		};
		for (const language of options.languages ?? []) register(language);
		const resolving = /* @__PURE__ */ new Map();
		const open = /* @__PURE__ */ new Map();
		/** Texts still coming in. */
		const opening = /* @__PURE__ */ new Map();
		/** Documents waiting for async \`options.resolve(name)\`. */
		const pendingOpen = /* @__PURE__ */ new Map();
		/** Queued diff computations by request id, in FIFO order. */
		const diffTasks = /* @__PURE__ */ new Map();
		let timer = null;
		const send = (message) => scope.postMessage(message);
		function targetOf(doc, asked) {
			const lineCount = doc.highlighter.text.lines;
			let wanted = asked.until;
			if (doc.tokenMode) {
				if (asked.tokensTo !== void 0) wanted = Math.max(wanted, asked.tokensTo);
				if (asked.tokenRanges) {
					for (const [, to] of asked.tokenRanges) if (to > wanted) wanted = to;
				}
			}
			return Math.min(lineCount, Math.max(0, wanted));
		}
		function replyTokens(id, doc, asked) {
			const hl = doc.highlighter;
			const total = hl.text.lines;
			if (total === 0) {
				send({
					t: "tokens",
					id,
					version: doc.version,
					seq: asked.seq,
					from: 1,
					lines: [],
					frontier: 0
				});
				return;
			}
			if (asked.tokenRanges) {
				const chunks = [];
				for (const [rawFrom, rawTo] of asked.tokenRanges) {
					const from = Math.max(1, Math.min(total, rawFrom));
					const to = Math.max(0, Math.min(total, rawTo));
					if (to < from) continue;
					const lines = [];
					for (let n = from; n <= to; n++) lines.push(hl.line(n) ?? []);
					chunks.push([from, lines]);
				}
				if (chunks.length === 0) {
					send({
						t: "tokens",
						id,
						version: doc.version,
						seq: asked.seq,
						from: 1,
						lines: [],
						frontier: hl.frontier
					});
					return;
				}
				if (chunks.length === 1) {
					const [from, lines] = chunks[0];
					send({
						t: "tokens",
						id,
						version: doc.version,
						seq: asked.seq,
						from,
						lines,
						frontier: hl.frontier
					});
					return;
				}
				send({
					t: "tokens",
					id,
					version: doc.version,
					seq: asked.seq,
					from: chunks[0][0],
					lines: [],
					ranges: chunks,
					frontier: hl.frontier
				});
				return;
			}
			const from = Math.max(1, Math.min(total, asked.tokensFrom ?? 1));
			const to = Math.max(from, Math.min(total, asked.tokensTo ?? asked.until));
			const lines = [];
			for (let n = from; n <= to; n++) lines.push(hl.line(n) ?? []);
			send({
				t: "tokens",
				id,
				version: doc.version,
				seq: asked.seq,
				from,
				lines,
				frontier: hl.frontier
			});
		}
		function reply(id, doc) {
			const asked = doc.asked;
			doc.asked = null;
			if (doc.tokenMode) {
				replyTokens(id, doc, asked);
				return;
			}
			try {
				const points = doc.highlighter.checkpoints(asked.from).map(([line, state]) => [line, encodeState(state)]);
				send({
					t: "states",
					id,
					version: doc.version,
					seq: asked.seq,
					points
				});
			} catch {
				doc.tokenMode = true;
				replyTokens(id, doc, asked);
			}
		}
		function run() {
			timer = null;
			const deadline = performance.now() + SLICE;
			for (const [diffId, task] of diffTasks) {
				diffTasks.delete(diffId);
				const hunks = diffText(task.original, task.modified, task.options);
				send({
					t: "diffResult",
					id: diffId,
					hunks
				});
				if (performance.now() >= deadline) break;
			}
			if (performance.now() < deadline) for (const [id, doc] of open) {
				if (!doc.asked) continue;
				const hl = doc.highlighter;
				const target = targetOf(doc, doc.asked);
				if (hl.ready(target)) {
					reply(id, doc);
					continue;
				}
				hl.work(deadline, target);
				if (doc.asked && hl.ready(target)) reply(id, doc);
				if (performance.now() >= deadline) break;
			}
			let hasUrgent = diffTasks.size > 0;
			if (!hasUrgent) {
				for (const doc of open.values()) if (doc.asked) {
					hasUrgent = true;
					break;
				}
			}
			if (!hasUrgent && performance.now() < deadline) for (const doc of open.values()) {
				if (doc.paused || doc.tokenMode) continue;
				const hl = doc.highlighter;
				if (!hl.ready(hl.text.lines)) {
					hl.work(deadline, hl.text.lines);
					if (performance.now() >= deadline) break;
				}
			}
			if (diffTasks.size > 0) {
				schedule();
				return;
			}
			for (const doc of open.values()) {
				if (doc.asked) {
					schedule();
					return;
				}
				if (!doc.paused && !doc.tokenMode && !doc.highlighter.ready(doc.highlighter.text.lines)) {
					schedule();
					return;
				}
			}
		}
		const schedule = () => {
			timer ??= setTimeout(run, 0);
		};
		function resolveLanguage(name) {
			const existing = known.get(name);
			if (existing) return Promise.resolve(existing);
			const inflight = resolving.get(name);
			if (inflight) return inflight;
			if (!options.resolve) return Promise.resolve(null);
			const promise = Promise.resolve().then(() => options.resolve(name)).then((resolved) => {
				resolving.delete(name);
				if (resolved) {
					if (!known.has(name)) known.set(name, resolved);
					register(resolved);
					return resolved;
				}
				return null;
			}, () => {
				resolving.delete(name);
				return null;
			});
			resolving.set(name, promise);
			return promise;
		}
		function openResolved(id, languageName, language, nested, tabSize, mode) {
			const inside = language ? languagesIn(language) : null;
			const missing = inside ? nested.find((name) => !inside.has(name)) : languageName;
			if (!language || missing) {
				send({
					t: "unsupported",
					id,
					missing
				});
				return false;
			}
			opening.set(id, {
				language,
				tabSize,
				mode,
				lines: []
			});
			return true;
		}
		function handleMessage(message) {
			if (message.t === "diff") {
				diffTasks.set(message.id, {
					id: message.id,
					original: message.original,
					modified: message.modified,
					options: message.options
				});
				schedule();
				return;
			}
			if (message.t === "cancelDiff") {
				diffTasks.delete(message.id);
				return;
			}
			if (message.t === "open") {
				const mode = message.mode ?? "auto";
				const immediate = known.get(message.language);
				if (immediate || !options.resolve) {
					openResolved(message.id, message.language, immediate ?? null, message.nested, message.tabSize, mode);
					return;
				}
				const pending = {
					nested: message.nested,
					tabSize: message.tabSize,
					mode,
					messages: [],
					closed: false
				};
				pendingOpen.set(message.id, pending);
				resolveLanguage(message.language).then((language) => {
					if (pending.closed || pendingOpen.get(message.id) !== pending) return;
					pendingOpen.delete(message.id);
					if (!openResolved(message.id, message.language, language, pending.nested, pending.tabSize, pending.mode)) return;
					for (const buffered of pending.messages) handleMessage(buffered);
				});
				return;
			}
			if (message.t === "close") {
				const waiting = pendingOpen.get(message.id);
				if (waiting) {
					waiting.closed = true;
					pendingOpen.delete(message.id);
				}
				open.delete(message.id);
				opening.delete(message.id);
				return;
			}
			const waiting = pendingOpen.get(message.id);
			if (waiting) {
				if (message.t === "read") waiting.messages = waiting.messages.filter((item) => item.t !== "read");
				else if (message.t === "cancel") waiting.messages = waiting.messages.filter((item) => item.t !== "read");
				waiting.messages.push(message);
				return;
			}
			if (message.t === "text") {
				const incoming = opening.get(message.id);
				if (!incoming) return;
				for (const line of message.lines) incoming.lines.push(line);
				if (!message.done) return;
				opening.delete(message.id);
				const tokenMode = incoming.mode === "tokens" || incoming.mode === "auto" && incoming.language.workerMode === "tokens";
				open.set(message.id, {
					highlighter: new CodeHighlighter(incoming.language, CodeText.of(incoming.lines), { tabSize: incoming.tabSize }),
					version: 0,
					tokenMode,
					paused: false,
					asked: null
				});
			} else {
				const doc = open.get(message.id);
				if (!doc) return;
				if (message.t === "change") {
					const changes = ChangeSet.of(message.changes.map(([from, to, insert]) => ({
						from,
						to,
						insert
					})), message.length);
					doc.highlighter.update(changes.apply(doc.highlighter.text), changes);
					doc.version++;
				} else if (message.t === "cancel") {
					doc.asked = null;
					doc.paused = true;
					return;
				} else {
					doc.paused = false;
					doc.asked = {
						from: message.from,
						until: message.until,
						tokensFrom: message.tokensFrom,
						tokensTo: message.tokensTo,
						tokenRanges: message.tokenRanges,
						seq: message.seq
					};
				}
			}
			schedule();
		}
		scope.addEventListener("message", (event) => {
			const message = event.data;
			if (!message || typeof message !== "object") return;
			handleMessage(message);
		});
	}
	// src/worker/default.ts
	serveCodeHighlighting([
		javascript,
		typescript,
		jsx,
		tsx,
		css,
		scss,
		json,
		html,
		vue,
		markdown,
		python,
		shell,
		sql,
		yaml
	]);
})();

//# sourceMappingURL=default-BWWFJmzn.js.map`,s=typeof self<"u"&&self.Blob&&new Blob(["(self.URL || self.webkitURL).revokeObjectURL(self.location.href);",r],{type:"text/javascript;charset=utf-8"});function a(t){let n;try{if(n=s&&(self.URL||self.webkitURL).createObjectURL(s),!n)throw"";const e=new Worker(n,{name:t?.name});return e.addEventListener("error",()=>{(self.URL||self.webkitURL).revokeObjectURL(n)}),e}catch{return new Worker("data:text/javascript;charset=utf-8,"+encodeURIComponent(r),{name:t?.name})}}export{a as default};
