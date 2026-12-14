% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_get_channels_tr38901
% MEX interface test for quadriga_lib.get_channels_tr38901.
% Scope: argument and output handling, 1-based indices, the channel struct array, optional inputs, error paths.
% The channels are tested in the Catch2 suite (test_get_channels_tr38901.cpp).

%% Setup: a 2x1 BS panel and a cross-polarized UT
bs = quadriga_lib.generate_antenna( '3gpp', 10, 3.5e9, [], [2, 1, 1, 1] );
ut = quadriga_lib.generate_antenna( 'xpol', 10 );

%% Basic call: one site with 3 sectors, 2 UTs per cell; UT fastest; 1-based chan_ind
[ chan, gain_dB, layout, chan_ind ] = quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 2, 7, [], 0 );
assertEqual( size( chan ), [ 1, 6 ] );
assertEqual( size( gain_dB ), [ 6, 3 ] );
assertEqual( class( chan_ind ), 'uint64' );
assertEqual( size( chan_ind ), [ 5, 6 ] );
assertEqual( chan_ind(2, :), uint64( 1 : 6 ) );
assertEqual( reshape( double( layout.links.i_rx( chan_ind(4, :) ) ), 1, [] ), 1 : 6 );     % row 4: the link, 1-based
assertEqual( reshape( double( layout.links.i_tx( chan_ind(4, :) ) ), 1, [] ), ones( 1, 6 ) );
assertEqual( chan_ind(3, :), uint64( ones( 1, 6 ) ) );
[ ~, best ] = max( gain_dB, [], 2 );
assertEqual( chan_ind(1, :), uint64( best' ) );
assertEqual( chan_ind(5, :), chan_ind(1, :) );                                % row 5: the serving sector, 1-based
assertEqual( size( chan(1).coeff, 1 ), 2 );                                  % 2 UT ports (xpol)
assertEqual( size( chan(1).coeff, 2 ), 2 );                                  % 2 BS ports
assertEqual( layout.links.method, '38.901' );
assertEqual( size( layout.pairing ), [ 2, 6 ] );
assertEqual( size( layout.wrap ), [ 0, 0 ] );                                 % no wrap vectors without the flag 'wrap' (input 15)

%% The returned layout gives the same channels through get_channels_layout
[ ch2, idx2 ] = quadriga_lib.get_channels_layout( layout );
keep = idx2(1, :) == chan_ind(1, idx2(2, :));
assertEqual( sum( keep ), 6 );
c2 = ch2(keep);
for n = 1 : 6
    assertEqual( chan(n).coeff, c2(n).coeff );
end

%% The layout tuples reach generate_layout: ISD 200 m, one sector, BS at 30 m, UTs outdoors at 1.8 m
[ ~, gt, Lt ] = quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 3, 5, 200, [0, NaN, 1], [], 30, 1.8, 0 );
L = quadriga_lib.generate_layout( 'UMa', 3, 3.5e9, 200, [0, NaN, 1], [], 30, 1.8, 0, [], [], [], [], [], 5 );
assertEqual( size( gt ), [ 3, 1 ] );
assertEqual( Lt.tx.pos, L.tx.pos );
assertEqual( Lt.rx.pos, L.rx.pos );

%% Method and bandwidth: the method reaches the links
[ ~, ~, Lm ] = quadriga_lib.get_channels_tr38901( bs, ut, 'UMi', 3.5e9, 1, 5, [], 0, [], [], [], [], [], '38.901_LB', [], [], [NaN, 4e8, 40] );
assertEqual( Lm.links.method, '38.901_LB' );
assertEqual( Lm.links.bandwidth, 4e8 );
assertEqual( double( Lm.links.n_ray_max ), 40 );

%% Optional inputs, also as []
a = quadriga_lib.get_channels_tr38901( bs, ut, 'UMi', [ 3.5e9, 28e9 ], 1, 5, [], 0 );
assertEqual( size( a ), [ 1, 6 ] );
assertEqual( a(4).center_freq, 28e9 );
b = quadriga_lib.get_channels_tr38901( bs, ut, 'UMi', 3.5e9, 1, 5, [], 0, [], [], [NaN, NaN, 10], [], [ 0.01, 5e-3 ] );
assertEqual( size( b(1).coeff, 4 ), 3 );
assertElementsAlmostEqual( norm( b(1).rx_pos(:, 3) - b(1).rx_pos(:, 1) ), 0.1, 'absolute', 1e-9 );
[ c, ~, Lc ] = quadriga_lib.get_channels_tr38901( bs, ut, 'UMi', 3.5e9, 1, 5, [], 0, [], [], [], [], [], '', { 'nlos', 'rays', 'wrap', 'nolinkgain' } );
assertTrue( all( Lc.links.los == 0 ) );
assertTrue( isfield( c, 'path_gain' ) );
c_on = quadriga_lib.get_channels_tr38901( bs, ut, 'UMi', 3.5e9, 1, 5, [], 0, [], [], [], [], [], '', { 'nlos', 'rays' } );
assertTrue( sum( abs( c(1).coeff(:) ).^2 ) > 1e4 * sum( abs( c_on(1).coeff(:) ).^2 ) );   % no path loss
[ ~, gd, Ld ] = quadriga_lib.get_channels_tr38901( bs, ut, 'UMi', 3.5e9, 1, 5, [], 0, [], [], [], 0, [], '', 'rsrp' );
assertTrue( all( Ld.rx.indoor == 0 ) );
[ ~, gl ] = quadriga_lib.get_channels_tr38901( bs, ut, 'UMi', 3.5e9, 1, 5, [], 0, [], [], [], 0 );
assertTrue( any( abs( gd(:) - gl(:) ) > 1e-6 ) );                               % RSRP and coupling gain differ
[ ~, o0 ] = quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 1, 5, [], 0, [], [], [], 1, [], '', [], 0 );   % input 16
[ ~, o1 ] = quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 1, 5, [], 0, [], [], [], 1, [], '', [], 1 );
assertTrue( all( o1(:) > o0(:) ) );                                             % the low-loss building model at all UTs
f = quadriga_lib.get_channels_tr38901( bs, ut, 'UMi', 3.5e9, 1, 5, [], 0, [], [], [], [], [], '', {'uplink', 'wrap'}, [], [], [], [], [], {} );
[ s, ~, ~, is ] = quadriga_lib.get_channels_tr38901( bs, ut, 'UMi', 3.5e9, 1, 5, [], 0, [], [], [], [], [], '', 'site' );
assertEqual( size( s ), [ 1, 9 ] );                                             % 3 sectors of the serving site per UT
assertEqual( is(2, :), uint64( [ 1, 1, 1, 2, 2, 2, 3, 3, 3 ] ) );
s = quadriga_lib.get_channels_tr38901( bs, ut, 'UMi', 3.5e9, 1, 5, [], 0, [], [], [], [], [], '', 'all' );
assertEqual( size( s ), [ 1, 9 ] );                                             % one site: all = site
g = quadriga_lib.get_channels_tr38901( bs, ut, 'UMi', 3.5e9, 1, 5, [], 0 );
assertEqual( f(1).tx_pos, g(1).rx_pos );
assertElementsAlmostEqual( f(1).coeff(:, :, 1), g(1).coeff(:, :, 1).', 'absolute', 0 );

%% UTs at given positions (input 19), n_ut = 0, without the flag 'wrap' (input 15): the real site at 1000 m; with it,
% the nearest wrap image at 133.97 m
P = [ 1000, 100; 0, 50; 1.5, NaN ];
[ cp, gp, Lp, ip ] = quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 0, 5, [], [0, NaN, 1], [], [], [], [], [], '', [], [], [], P );
assertEqual( size( cp ), [ 1, 2 ] );
assertEqual( size( gp ), [ 2, 1 ] );
assertEqual( Lp.rx.pos(1:2, :), P(1:2, :) );
assertEqual( Lp.rx.name', { 'UT1', 'UT2' } );
assertEqual( ip(2, :), uint64( [ 1, 2 ] ) );
assertElementsAlmostEqual( norm( cp(1).rx_pos(1:2, 1) - cp(1).tx_pos(1:2, 1) ), 1000, 'absolute', 1e-6 );
cw = quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 0, 5, [], [0, NaN, 1], [], [], [], [], [], '', 'wrap', [], [], P(:, 1)' );                         % [1, 3]: one UT
assertEqual( size( cw ), [ 1, 1 ] );
assertElementsAlmostEqual( norm( cw(1).rx_pos(1:2, 1) - cw(1).tx_pos(1:2, 1) ), 133.97, 'absolute', 0.01 );
[ ~, ~, Lq ] = quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 0, 5, [], [0, NaN, 1], [], [], ...
    [NaN, NaN, 2, NaN, NaN, 180, 90], 0, [], '', [], [], [], P );                                % ut: speed, heading, direction
assertElementsAlmostEqual( Lq.rx.direction(1, :), [ pi/2, pi/2 ], 'absolute', 1e-12 );
assertElementsAlmostEqual( Lq.rx.orientation(3, :), [ pi, pi ], 'absolute', 1e-12 );
assertElementsAlmostEqual( Lq.rx.speed, [ 2; 2 ], 'absolute', 0 );
Q = [ linspace( 30, 1000, 20 ); zeros( 1, 20 ); 1.5 * ones( 1, 20 ) ];                                 % no 'los', 'nlos': drawn
[ ~, ~, Ld ] = quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 0, 1, [], 0, [], [], [], 0, [], '', [], [], [], Q );
assertTrue( any( Ld.links.los == 1 ) && any( Ld.links.los == 0 ) );

%% flags (input 15), 'oxygen' at 60 GHz: gain_dB and the channels as attach_terminals and get_channels_layout; off by
% default
call = @(varargin) quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 60e9, 1, 5, [], 0, [], [], [], [], [], '', varargin{:} );
args = { {}, { [] }, { { 'oxygen', 'wrap' } } };
gains = cell( 1, 3 );
for n = 1 : 3
    flag = {};
    if n == 3
        flag = 'oxygen';
    end
    [ co, gains{n}, Lo, io ] = call( args{n}{:} );
    [ node, ~, go ] = quadriga_lib.attach_terminals( Lo, flag );
    assertElementsAlmostEqual( gains{n}, go, 'absolute', 1e-10 );
    assertEqual( io(1, :), node' );
    ref = quadriga_lib.get_channels_layout( Lo, flag, node );
    assertEqual( { co.name }, { ref.name } );                                   % still the downlink
    for k = 1 : numel( ref )
        assertTrue( max( abs( co(k).coeff(:) - ref(k).coeff(:) ) ) <= 1e-12 * max( abs( ref(k).coeff(:) ) ) );
    end
end
assertTrue( all( gains{3}(:) < gains{1}(:) ) );

%% One array per frequency as a struct array: the grip loss of each band (TR 38.901 Table 7.6.14.2-2, grip 3, location 4:
% 7.8 dB at 7 GHz, 3.3 dB at 15 GHz) against the UT without grip; one struct or the same struct per frequency agree
u0 = quadriga_lib.generate_antenna( '3GPP-UT', 30, 7e9, [], [], [], [], [], [], [], 4, 0 );
u7 = quadriga_lib.generate_antenna( '3GPP-UT', 30, 7e9, [], [], [], [], [], [], [], 4, 3 );
u15 = quadriga_lib.generate_antenna( '3GPP-UT', 30, 15e9, [], [], [], [], [], [], [], 4, 3 );
[ c0, g0 ] = quadriga_lib.get_channels_tr38901( bs, u0, 'UMi', [ 7e9, 15e9 ], 1, 17, [], 0 );
[ c1, g1 ] = quadriga_lib.get_channels_tr38901( bs, [ u7, u15 ], 'UMi', [ 7e9, 15e9 ], 1, 17, [], 0 );
assertEqual( size( c1 ), [ 1, 6 ] );
loss = [ 7.8, 7.8, 7.8, 3.3, 3.3, 3.3 ];
for n = 1 : 6
    ratio = sum( abs( c1(n).coeff(:) ).^2 ) / sum( abs( c0(n).coeff(:) ).^2 );
    assertElementsAlmostEqual( 10 * log10( ratio ), -loss(n), 'absolute', 1e-9 );
end
assertElementsAlmostEqual( g1, g0 - 7.8, 'absolute', 1e-9 );
c2 = quadriga_lib.get_channels_tr38901( [ bs, bs ], [ ut, ut ], 'UMa', [ 3.5e9, 28e9 ], 1, 5, [], 0 );
c3 = quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', [ 3.5e9, 28e9 ], 1, 5, [], 0 );
for n = 1 : 6
    assertTrue( max( abs( c2(n).coeff(:) - c3(n).coeff(:) ) ) <= 1e-12 * max( abs( c3(n).coeff(:) ) ) );
end
assert_throws( @() quadriga_lib.get_channels_tr38901( [ bs, bs, bs ], ut, 'UMa', [ 3.5e9, 28e9 ], 1, 5, [], 0 ), ...
    'Input ''bs_array'' must hold one array or one per frequency (2), but holds 3.' );                                % C++
assert_throws( @() quadriga_lib.get_channels_tr38901( bs, [ ut, ut ], 'UMa', 3.5e9, 1, 5, [], 0 ), ...
    'Input ''ut_array'' must hold one array or one per frequency (1), but holds 2.' );                                % C++

%% Defaults: 3.5 GHz, one UT per cell of the 12 InH cells
h = quadriga_lib.get_channels_tr38901( bs, ut, 'InH_Open', [], [], 1 );
assertEqual( size( h ), [ 1, 12 ] );
assertEqual( h(1).center_freq, 3.5e9 );

%% Outputs: none and fewer
quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 2, 7, [], 0 );
assertTrue( isequaln( ans, chan ) );

%% scenpar (input 20): the LOS path and its ground reflection at all BS nodes
P = [ 100, 300; 0, 0; 1.5, 1.5 ];
[ cr, ~, Lr ] = quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 0, 1, [], 0, [], [], [], 0, [], '', { 'los', 'rays' }, [], [], P, [], struct( 'GR_enabled', 1, 'NumClusters', 1 ) );
assertEqual( size( cr(1).coeff, 3 ), 2 );
assertEqual( Lr.tx.scenpar_override.GR_enabled, ones( size( Lr.tx.pos, 2 ), 1 ) );

%% bs_pos (input 19): two given sites, channels to all 6 sectors; 'wrap' throws
S = [ 0, 400; 0, 100; NaN, 30 ];
[ cb, gb, Lb ] = quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 1, 3, [], [], [], [], [], [], [], '', 'all', [], [], [], S );
assertEqual( size( gb ), [ 6, 6 ] );
assertEqual( numel( cb ), 36 );
assertEqual( Lb.tx.pos(3, 4), 30 );
assert_throws( @() quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 1, 3, [], [], [], [], [], [], [], '', 'wrap', [], [], [], S ), 'Flag ''wrap'' cannot be used with ''bs_pos''' );   % C++

%% Type handling: single frequency, int32 counts
k = quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', single( 3.5e9 ), int32( 2 ), 7, [], int32( 0 ) );
assertEqual( size( k ), [ 1, 6 ] );

%% Errors
assert_throws( @() quadriga_lib.get_channels_tr38901( bs, ut ), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.get_channels_tr38901( bs, ut, '38.901_UMa' ), 'Input ''scenario'' must be ''UMa'', ' );   % C++, short names only
assert_throws( @() quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 1, 1, [], 0, [], [], [], [], [], '', [], NaN, [], [], [], [], {}, 1 ), 'Wrong number of input arguments.' );
assert_throws( @() call( [ true, false ] ), 'Input ''flags'' must be a char array, a string or a cell array of strings.' );
assert_throws( @() call( 'y' ), 'Input ''flags'' has the unknown flag ''y''; allowed: ''site'', ''all'', ''los'', ''nlos'', ''rays'', ''rsrp'', ''nolinkgain'', ''uplink'', ''oxygen'', ''wrap'', ''sns'', ''nearfield'', ''blockage'', ''selfblock'', ''grip'', ''global''.' );   % C++
assert_throws( @() call( [], 2 ), 'Input ''o2i_low'' must be in [0, 1], or NaN.' );                                    % C++, input 16
assert_throws( @() call( [], NaN, [ NaN, 4e8 ] ), 'Input ''anchor'': entry ''bandwidth'' applies to the methods' );   % C++, input 17
assert_throws( @() call( [], NaN, [], [], [], [], 5 ), 'Input ''config_dirs'' must be a cell array of strings.' );     % input 21
assert_throws( @() call( [], NaN, [], [], [], struct( 'Foo', 1 ) ), 'Input ''scenpar'': ''Foo'' is not a scenario parameter.' );   % C++, input 20
assert_throws( @() out5( bs, ut, 'UMa' ), 'Wrong number of output arguments.' );
assert_throws( @() quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 0, 1, [], 0, [], [], [], [], [], '', [], [], [], [ 1; 2 ] ), ...
    'Input ''ut_pos'' must have 3 rows (x, y, z), but has 2.' );                                                      % C++, input 19
assert_throws( @() quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 0, 1, [], 0 ), 'Input ''n_ut'' must be at least 1 when ''ut_pos'' is empty.' );   % C++
assert_throws( @() quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 0, 1, [], 0, [], [], [], [], [], '', [], [], [], [ 0; 0; 25 ] ), ...
    'Input ''ut_pos'': the UT of column 0 is at the position of site ''BS1''' );                                       % C++, no link
assert_throws( @() quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 1, 1, [], 0, [], [], [], [], [ 1, 2, 3 ] ), 'Input ''time_grid'' must have at most 2 entries' );   % C++
assert_throws( @() quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 1, 1, [], 0, [], [], [], [], [], '', { 'los', 'nlos' } ), 'Input ''flags'' cannot have both ''los'' and ''nlos''.' );    % C++

end

% Request 5 outputs so that the output-count guard fires
function out5(varargin)
[~, ~, ~, ~, ~] = quadriga_lib.get_channels_tr38901( varargin{:} ); %#ok<ASGLU>
end

% Assert that fn() raises an error whose message contains expected (substring).
function assert_throws(fn, expected)
try
    fn();
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expected)) %#ok<STREMP>
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expected, '", GOT: "', ME.message, '"']);
    end
end
end
