% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_get_channels_from_rays
% MEX interface test for quadriga_lib.get_channels_from_rays.
% Scope: argument and output handling, 1-based indices, the channel struct array, the rays as input, error paths.
% The link gain, the segments and the mobility are tested in the Catch2 suite (test_init_link_states.cpp).

%% Setup: 2 Tx sites and 2 Rx terminals (U1 moves north at 2 m/s), two bands, the rays of the 4 links
fn_tx = 'test_get_channels_from_rays_tx.csv';
fn_rx = 'test_get_channels_from_rays_rx.csv';
cleanup = onCleanup( @() delete_files( { fn_tx, fn_rx } ) ); %#ok<NASGU>
L = make_layout( fn_tx, fn_rx, [ 2e9, 3.5e9 ] );
L2 = quadriga_lib.init_link_states( L, '38.901', [], [], [], [], '', 5 );
rays = quadriga_lib.generate_rays( L2 );

%% Basic call: Tx node fastest, then Rx node, then frequency; 1-based indices
[ ch, chan_ind ] = quadriga_lib.get_channels_from_rays( L2, rays );
assertEqual( size( ch ), [ 1, 8 ] );
assertEqual( { ch.name }, { 'A_U1', 'B_U1', 'A_U2', 'B_U2', 'A_U1', 'B_U1', 'A_U2', 'B_U2' } );
assertEqual( chan_ind, uint64( [ 1, 2, 1, 2, 1, 2, 1, 2; 1, 1, 2, 2, 1, 1, 2, 2; 1, 1, 1, 1, 2, 2, 2, 2; 1, 2, 3, 4, 1, 2, 3, 4; 3, 3, 3, 3, 3, 3, 3, 3 ] ) );   % row 4: link; row 5: none
assertEqual( ch(1).center_freq, 2e9 );
assertEqual( ch(5).center_freq, 3.5e9 );
assertEqual( ch(2).tx_pos, [ 1000; 0; 25 ] );
assertEqual( ch(3).rx_pos, [ 900; 0; 1.5 ] );
n_path = size( ch(1).coeff, 3 );
assertEqual( size( ch(1).coeff ), [ 2, 2, n_path ] );                        % the generic antenna has two ports; 1 snapshot
assertEqual( size( ch(1).delay ), [ 2, 2, n_path ] );
assertFalse( isfield( ch, 'path_gain' ) );                                      % taps
assertEqual( ch(1).delay(1, 1, 1), 0 );                                         % the LOS tap is the delay reference
assertTrue( any( ch(1).delay(:) > 0 ) && all( isfinite( ch(1).coeff(:) ) ) );

%% Rays and taps of one call are those of the single call of all stages
[ ch2, chan_ind2 ] = quadriga_lib.get_channels_layout( L2 );
assertTrue( isequaln( ch2, ch ) );
assertEqual( chan_ind2, chan_ind );

%% Optional inputs: i_link (1-based, the links of rays), times, output, mobility, overlap, oxygen, absolute
[ ch, chan_ind ] = quadriga_lib.get_channels_from_rays( L2, rays(1:2), [], [ 1; 2 ] );     % links 1 and 2: terminal U1 with both sites
assertEqual( size( ch ), [ 1, 4 ] );
assertEqual( chan_ind, uint64( [ 1, 2, 1, 2; 1, 1, 1, 1; 1, 1, 2, 2; 1, 2, 1, 2; 3, 3, 3, 3 ] ) );
ch = quadriga_lib.get_channels_from_rays( L2, rays([ 3, 1 ]), [], [ 3, 1 ] );              % links in another order: the channels follow the nodes
assertEqual( { ch.name }, { 'A_U1', 'A_U2', 'A_U1', 'A_U2' } );
ch = quadriga_lib.get_channels_from_rays( L2, rays, [], [], [], [ 0, 1, 2 ] );                % U1 moves 2 m/s north: positions at 0, 1, 2 s
assertEqual( size( ch(1).coeff, 4 ), 3 );
assertElementsAlmostEqual( ch(1).rx_pos, [ 100, 100, 100; 0, 2, 4; 1.5, 1.5, 1.5 ], 'absolute', 1e-12 );
assertEqual( ch(3).rx_pos, repmat( [ 900; 0; 1.5 ], 1, 3 ) );                    % a static terminal is repeated
ch = quadriga_lib.get_channels_from_rays( L2, rays, 'rays', [], [], [] );
assertTrue( isfield( ch, 'path_gain' ) );
assertEqual( size( ch(1).path_gain, 1 ), size( ch(1).coeff, 3 ) );
rs = quadriga_lib.generate_rays( L2, [], 'scatterers' );
chd = quadriga_lib.get_channels_from_rays( L2, rs, 'drift', [], [], [ 0, 1, 2 ] );  % needs the scatterers
assertEqual( size( chd(1).coeff, 4 ), 3 );
chp = quadriga_lib.get_channels_from_rays( L2, rs, 'phase', [], [], [ 0, 1, 2 ] );
assertEqual( size( chp(1).coeff ), size( chd(1).coeff ) );
cho = quadriga_lib.get_channels_from_rays( L2, rays, 'oxygen', [], [], [], 0.5 );   % oxygen absorption
assertEqual( size( cho(1).coeff ), [ 2, 2, n_path ] );
cha = quadriga_lib.get_channels_from_rays( L2, rays, 'absolute', [], [], [], 0.5 );   % LOS delay in all delays
dist = sqrt( 100^2 + 23.5^2 );
assertElementsAlmostEqual( cha(1).delay(1, 1, 1), dist / 299792458, 'absolute', 1e-15 );
chv = quadriga_lib.get_channels_from_rays( L2, rays, [], [], [], [], 0.2 );   % overlap
assertEqual( size( chv ), [ 1, 8 ] );
chg = quadriga_lib.get_channels_from_rays( L2, rays, 'nolinkgain', [], [], [], 0.5 );   % without link gain: far more power
assertTrue( sum( abs( chg(1).coeff(:) ).^2 ) > 1e4 * sum( abs( ch2(1).coeff(:) ).^2 ) );
assertTrue( isequaln( quadriga_lib.get_channels_layout( L2, 'nolinkgain', [], [], 0.5 ), chg ) );
L2p = L2;
L2p.pairing = [ 2; 1 ];                                                         % only the pair (site B, terminal U1): 1-based
[ ch, chan_ind ] = quadriga_lib.get_channels_from_rays( L2p, rays );
assertEqual( { ch.name }, { 'B_U1', 'B_U1' } );
assertEqual( chan_ind, uint64( [ 2, 2; 1, 1; 1, 2; 2, 2; 3, 3 ] ) );

%% Edited rays: powers of 0 give channels without power
re = rays;
re{1}(1).power(:) = 0;
ch = quadriga_lib.get_channels_from_rays( L2, re, 'rays', [], [], [] );
assertEqual( ch(1).path_gain, zeros( size( ch(1).path_gain ) ) );
assertTrue( any( ch(3).path_gain(:) > 0 ) );

%% i_tx_node: one Tx node per terminal, 1-based; the reference is the part of the call with all Tx nodes
fn_tx_s = 'test_get_channels_from_rays_tx_sectors.csv';
fn_rx_s = 'test_get_channels_from_rays_rx_sectors.csv';
cleanup_s = onCleanup( @() delete_files( { fn_tx_s, fn_rx_s } ) ); %#ok<NASGU>
Ls = quadriga_lib.init_link_states( make_sectors( fn_tx_s, fn_rx_s, [ 2e9, 3.5e9 ] ), '38.901', [], [], [], [], '', 5 );
rays_s = quadriga_lib.generate_rays( Ls );
call = @(M, node) quadriga_lib.get_channels_from_rays( M, rays_s, [], [], node );
[ full, chan_ind_full ] = quadriga_lib.get_channels_from_rays( Ls, rays_s );
assertEqual( size( full ), [ 1, 24 ] );                                         % 4 Tx nodes, 3 Rx nodes, 2 bands
assertTrue( max( abs( abs( full(1).coeff(:) ) - abs( full(2).coeff(:) ) ) ) > 0.01 * max( abs( full(1).coeff(:) ) ) );   % the sectors differ
[ ch, chan_ind ] = call( Ls, [ 4; 1 ] );                                        % U1: B:1, U2: A:0
assertEqual( chan_ind, uint64( [ 4, 4, 1, 4, 4, 1; 1, 2, 3, 1, 2, 3; 1, 1, 1, 2, 2, 2; 2, 2, 3, 2, 2, 3; 4, 4, 1, 4, 4, 1 ] ) );
node_rx = [ 4, 4, 1 ];                                                          % the Tx node of each Rx node
assert_same_channels( ch, full( double( chan_ind_full(1, :) ) == node_rx( chan_ind_full(2, :) ) ) );
assert_same_channels( call( Ls, int32( [ 4, 1 ] ) ), ch );                      % another class and orientation
[ ch_all, chan_ind_all ] = call( Ls, [] );                                      % [] = all Tx nodes
assertEqual( chan_ind_all, chan_ind_full );
assert_same_channels( ch_all, full );
assertEqual( chan_ind_full(5, :), uint64( 5 * ones( 1, 24 ) ) );                  % no serving node: the number of Tx nodes + 1
[ ch_all, chan_ind_all ] = quadriga_lib.get_channels_from_rays( Ls, rays_s, 'all', [], [ 4, 1 ] );   % all channels, i_tx_node in row 5
assert_same_channels( ch_all, full );
assertEqual( chan_ind_all(1:4, :), chan_ind_full(1:4, :) );
assertEqual( chan_ind_all(5, :), uint64( node_rx( chan_ind_full(2, :) ) ) );
node = quadriga_lib.attach_terminals( Ls );                                     % the output of attach_terminals as it is
[ ~, chan_ind ] = call( Ls, node );
assertEqual( chan_ind(1, :), repmat( node( [ 1, 1, 2 ] ).', 1, 2 ) );
i_link = find( double( Ls.links.i_rx ) == 2 );                                  % only the links of U2
[ ~, chan_ind ] = quadriga_lib.get_channels_from_rays( Ls, rays_s( i_link ), [], i_link, [ 4, 1 ] );
assertEqual( chan_ind, uint64( [ 1, 1; 3, 3; 1, 2; 3, 3; 1, 1 ] ) );
Lsp = Ls;
Lsp.pairing = [ 2; 1 ];                                                         % U1 with site B, U2 has no pairs
[ ~, chan_ind ] = call( Lsp, [ 4, 1 ] );
assertEqual( chan_ind, uint64( [ 4, 4, 4, 4; 1, 2, 1, 2; 1, 1, 2, 2; 2, 2, 2, 2; 4, 4, 4, 4 ] ) );
Lsp.pairing = [ 1; 1 ];                                                         % U1 with site A only
assert_throws( @() call( Lsp, [ 4, 1 ] ), 'Terminal ''U1'': ''pairing'' of the layout does not link it to the site ''B''' );              % C++
assert_throws( @() call( Ls, [ 4, 4, 1 ] ), 'Input ''i_tx_node'' must be empty or have one entry per Rx terminal.' );                       % C++
assert_throws( @() call( Ls, [ 4, 5 ] ), 'Entry 2: Input ''i_tx_node'' must be the index of a Tx node.' );                                  % C++, 1-based
assert_throws( @() call( Ls, [ 4, 0 ] ), 'Entries in ''i_tx_node'' cannot be 0 (1-based index).' );

%% Outputs: none and fewer
quadriga_lib.get_channels_from_rays( L2, rays );
assertTrue( isequaln( ans, ch2 ) );
chn = quadriga_lib.get_channels_from_rays( L2, rays );
assertTrue( isequaln( chn, ch2 ) );

%% Type handling: int32 links, single times as a column, rays with single entries
ch = quadriga_lib.get_channels_from_rays( L2, rays(1:2), [], int32( [ 1; 2 ] ), [], single( [ 0; 1; 2 ] ) );
assertEqual( size( ch ), [ 1, 4 ] );
assertEqual( size( ch(1).coeff, 4 ), 3 );
rsg = rays;
rsg{1}(1).power = single( rsg{1}(1).power );
rsg{1}(1).path_type = int8( rsg{1}(1).path_type );
ch = quadriga_lib.get_channels_from_rays( L2, rsg );
assertEqual( size( ch ), [ 1, 8 ] );

%% Errors
assert_throws( @() quadriga_lib.get_channels_from_rays( L2 ), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.get_channels_from_rays( L2, rays, [], [], [], [], 0.5, 1 ), 'Wrong number of input arguments.' );
assert_throws( @() out3( L2, rays ), 'Wrong number of output arguments.' );
assert_throws( @() quadriga_lib.get_channels_from_rays( 1, rays ), 'Input ''layout'' must be a 1x1 struct.' );
assert_throws( @() quadriga_lib.get_channels_from_rays( L2, 5 ), 'Input ''rays'' must be a cell array of struct arrays.' );
assert_throws( @() quadriga_lib.get_channels_from_rays( L2, { 1 } ), 'Input ''rays{1}'' must be a struct.' );
bad = rays;
bad{1} = rmfield( bad{1}, 'delay' );
assert_throws( @() quadriga_lib.get_channels_from_rays( L2, bad ), 'Field ''delay'' is missing in ''rays{1}''.' );
assert_throws( @() quadriga_lib.get_channels_from_rays( L2, rays, [], 0 ), 'Entries in ''i_link'' cannot be 0 (1-based index).' );
assert_throws( @() quadriga_lib.get_channels_from_rays( L2, rays, [], 1 ), 'Input ''rays'' must have one entry per link of ''i_link''.' );               % C++
assert_throws( @() quadriga_lib.get_channels_from_rays( L2, rays, { 'phase', 'drift' } ), 'Flags ''phase'' and ''drift'' cannot be combined.' );     % C++
assert_throws( @() quadriga_lib.get_channels_from_rays( L2, rays, 'drift', [], [], [] ), 'Mobility ''drift'' needs ''rays.fbs_pos''' );          % C++
assert_throws( @() quadriga_lib.get_channels_from_rays( L2, rays, [], [], [], [], 2 ), 'Input ''overlap'' must be in [0, 1].' );                  % C++, input 7
assert_throws( @() quadriga_lib.get_channels_from_rays( L, rays ), 'Call ''init_link_states'' first.' );                                          % C++
L2p.pairing = [ 0; 1 ];
assert_throws( @() quadriga_lib.get_channels_from_rays( L2p, rays ), 'Entries in ''layout.pairing'' cannot be 0 (1-based index).' );

end

% Layout: BS A (origin) and B (1 km east) with the scenario UMa; UT U1 moves north at 2 m/s, UT U2 is static
function L = make_layout(fn_tx, fn_rx, freq)
write_text( fn_tx, 'name,x,y,z,scenario\nA,0,0,25,UMa\nB,1000,0,25,UMa\n' );
write_text( fn_rx, 'name,x,y,z,indoor,speed,direction_az\nU1,100,0,1.5,0,2,90\nU2,900,0,1.5,0,,\n' );
L = quadriga_lib.layout_csv_read( fn_tx, fn_rx, '', freq );
end

% Layout: sites A and B with two sectors each (headings 20, 200, 100 and 220 deg) and directional antennas; terminals U1
% (two nodes) and U2; 5 clusters of 4 rays. Tx nodes: A:0, A:1, B:0, B:1; Rx nodes: U1:0, U1:1, U2:0
function L = make_sectors(fn_tx, fn_rx, freq)
write_text( fn_tx, 'name,sector,x,y,z,heading,scenario\nA,0,0,0,25,20,UMa\nA,1,,,,200,\nB,0,1000,0,25,100,UMa\nB,1,,,,220,\n' );
write_text( fn_rx, 'name,sector,x,y,z,indoor\nU1,0,100,30,1.5,0\nU1,1,,,,\nU2,0,900,-40,1.5,0\n' );
L = quadriga_lib.layout_csv_read( fn_tx, fn_rx, '', freq );
L.tx.scenpar_override = struct( 'NumClusters', 5 * ones( 4, 1 ), 'NumSubPaths', 4 * ones( 4, 1 ), 'NumClusters_min', zeros( 4, 1 ) );
L = quadriga_lib.set_antenna( L, '3GPP', struct( 'panel', [ 2, 1, 1, 1 ] ) );
end

% Coefficients within 1e-12 of the largest magnitude of the channel, delays within 1e-12 relative plus 1e-18 s
function assert_same_channels(ch, ref)
assertEqual( { ch.name }, { ref.name } );
for n = 1 : numel( ref )
    assertEqual( size( ch(n).coeff ), size( ref(n).coeff ) );
    assertEqual( size( ch(n).delay ), size( ref(n).delay ) );
    assertTrue( all( abs( ch(n).coeff(:) - ref(n).coeff(:) ) <= 1e-12 * max( abs( ref(n).coeff(:) ) ) ) );
    assertTrue( all( abs( ch(n).delay(:) - ref(n).delay(:) ) <= 1e-12 * abs( ref(n).delay(:) ) + 1e-18 ) );
end
end

% Request 3 outputs so that the output-count guard fires
function out3(varargin)
[~, ~, ~] = quadriga_lib.get_channels_from_rays( varargin{:} ); %#ok<ASGLU>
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

% Write a text file; escapes such as \n in the text are converted by fprintf (the texts hold no percent signs)
function write_text(fn, text)
fid = fopen(fn, 'w');
fprintf(fid, text);
fclose(fid);
end

% Delete the files that exist
function delete_files(files)
for n = 1 : numel(files)
    if exist(files{n}, 'file')
        delete(files{n});
    end
end
end
