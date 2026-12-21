% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_get_channels_layout
% MEX interface test for quadriga_lib.get_channels_layout.
% Scope: argument and output handling, 1-based indices, defaults, the channel struct array, error paths.
% The pipeline, the batches and the link gain are tested in the Catch2 suite (test_get_channels_layout.cpp).

%% Setup: 2 Tx sites and 2 Rx terminals (U1 moves north at 2 m/s), two bands; the layout has no links yet
fn_tx = 'test_get_channels_layout_tx.csv';
fn_rx = 'test_get_channels_layout_rx.csv';
cleanup = onCleanup( @() delete_files( { fn_tx, fn_rx } ) ); %#ok<NASGU>
L = make_layout( fn_tx, fn_rx, [ 2e9, 3.5e9 ] );
assertTrue( isempty( L.links.i_tx ) );

%% Basic call: the link states are drawn for this call only; Tx node fastest, then Rx node, then frequency
[ ch, chan_ind ] = quadriga_lib.get_channels_layout( L, [], [], [], 0.5, '', 5 );
assertEqual( size( ch ), [ 1, 8 ] );
assertEqual( { ch.name }, { 'A_U1', 'B_U1', 'A_U2', 'B_U2', 'A_U1', 'B_U1', 'A_U2', 'B_U2' } );
assertEqual( chan_ind, uint64( [ 1, 2, 1, 2, 1, 2, 1, 2; 1, 1, 2, 2, 1, 1, 2, 2; 1, 1, 1, 1, 2, 2, 2, 2; 1, 2, 3, 4, 1, 2, 3, 4; 3, 3, 3, 3, 3, 3, 3, 3 ] ) );   % row 4: link; row 5: none
assertEqual( ch(1).center_freq, 2e9 );
assertEqual( ch(5).center_freq, 3.5e9 );
assertEqual( ch(2).tx_pos, [ 1000; 0; 25 ] );
assertEqual( size( ch(1).coeff, 1 ), 2 );                                    % generic antennas: two ports each
assertEqual( size( ch(1).coeff, 2 ), 2 );
assertFalse( isfield( ch, 'path_gain' ) );
assertTrue( isempty( L.links.i_tx ) );                                          % the layout is unchanged
L2 = quadriga_lib.init_link_states( L, '38.901', [], [], [], [], '', 5 );
ch2 = quadriga_lib.get_channels_layout( L2 );                                   % the same with filled links
assertTrue( isequaln( ch2, ch ) );

%% Optional inputs: times, output, mobility, overlap, method, seed, config_dirs
ch = quadriga_lib.get_channels_layout( L2, [], [], [ 0, 1, 2 ] );
assertEqual( size( ch(1).coeff, 4 ), 3 );
assertElementsAlmostEqual( ch(1).rx_pos, [ 100, 100, 100; 0, 2, 4; 1.5, 1.5, 1.5 ], 'absolute', 1e-12 );   % U1 moves 2 m/s north
ch = quadriga_lib.get_channels_layout( L2, 'rays', [], [] );
assertTrue( isfield( ch, 'path_gain' ) );
chp = quadriga_lib.get_channels_layout( L2, 'phase', [], [ 0, 1 ], 0.2, '38.901' );
assertEqual( size( chp(1).coeff, 4 ), 2 );
chq = quadriga_lib.get_channels_layout( L, [], [], [], 0.5, 'quadriga', 5 );   % another method needs empty links
assertEqual( size( chq ), [ 1, 8 ] );
chs = quadriga_lib.get_channels_layout( L, [], [], [], 0.5, '', 6 );
assertFalse( isequal( chs(1).coeff, ch2(1).coeff ) );                     % another seed, other channels
chd = quadriga_lib.get_channels_layout( L, [], [], [], 0.5, '', 5, {} );
assertTrue( isequaln( chd, ch2 ) );
folder = [ tempname(), '_conf' ];
mkdir( folder );
cleanup2 = onCleanup( @() rmdir( folder, 's' ) ); %#ok<NASGU>
copyfile( L2.links.conf_files{2}, fullfile( folder, 'MyUMa.conf' ) );
Lc = L;
Lc.tx.scenario = { 'MyUMa'; 'MyUMa' };
chc = quadriga_lib.get_channels_layout( Lc, [], [], [], 0.5, '', 5, folder );   % a user conf file in config_dirs
assertEqual( size( chc ), [ 1, 8 ] );

%% Antennas of the layout: an omni-directional Tx antenna has one port
Lo = quadriga_lib.set_antenna( L, 'omni', [], [] );
ch = quadriga_lib.get_channels_layout( Lo, [], [], [], 0.5, '', 5 );
assertEqual( size( ch(1).coeff, 2 ), 1 );
assertEqual( size( ch(1).coeff, 1 ), 2 );

%% Pairing: 1-based (site, terminal) pairs select the channels of the output
Lp = L2;
Lp.pairing = [ 2, 1; 1, 2 ];                                                    % (B, U1) and (A, U2)
[ ch, chan_ind ] = quadriga_lib.get_channels_layout( Lp );
assertEqual( { ch.name }, { 'B_U1', 'A_U2', 'B_U1', 'A_U2' } );                       % terminal U1 first
assertEqual( chan_ind, uint64( [ 2, 1, 2, 1; 1, 2, 1, 2; 1, 1, 2, 2; 2, 3, 2, 3; 3, 3, 3, 3 ] ) );

%% i_tx_node: one Tx node per terminal, 1-based; the reference is the part of the call with all Tx nodes
fn_tx_s = 'test_get_channels_layout_tx_sectors.csv';
fn_rx_s = 'test_get_channels_layout_rx_sectors.csv';
cleanup_s = onCleanup( @() delete_files( { fn_tx_s, fn_rx_s } ) ); %#ok<NASGU>
Ls = make_sectors( fn_tx_s, fn_rx_s, [ 2e9, 3.5e9 ] );
call = @(M, node) quadriga_lib.get_channels_layout( M, [], node, [], 0.5, '', 5 );
[ full, chan_ind_full ] = quadriga_lib.get_channels_layout( Ls, [], [], [], 0.5, '', 5 );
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
[ ch_all, chan_ind_all ] = quadriga_lib.get_channels_layout( Ls, 'all', [ 4, 1 ], [], 0.5, '', 5 );   % all channels, i_tx_node in row 5
assert_same_channels( ch_all, full );
assertEqual( chan_ind_all(1:4, :), chan_ind_full(1:4, :) );
assertEqual( chan_ind_all(5, :), uint64( node_rx( chan_ind_full(2, :) ) ) );
Lf = quadriga_lib.init_link_states( Ls, '38.901', [], [], [], [], '', 5 );
node = quadriga_lib.attach_terminals( Lf );                                     % the output of attach_terminals as it is
[ ~, chan_ind ] = quadriga_lib.get_channels_layout( Lf, [], node );
assertEqual( chan_ind(1, :), repmat( node( [ 1, 1, 2 ] ).', 1, 2 ) );
Lsp = Ls;
Lsp.pairing = [ 2; 1 ];                                                         % U1 with site B, U2 has no pairs
[ ~, chan_ind ] = call( Lsp, [ 4, 1 ] );
assertEqual( chan_ind, uint64( [ 4, 4, 4, 4; 1, 2, 1, 2; 1, 1, 2, 2; 2, 2, 2, 2; 4, 4, 4, 4 ] ) );
Lsp.pairing = [ 1; 1 ];                                                         % U1 with site A only
assert_throws( @() call( Lsp, [ 4, 1 ] ), 'Terminal ''U1'': ''pairing'' of the layout does not link it to the site ''B''' );              % C++
assert_throws( @() call( Ls, [ 4, 4, 1 ] ), 'Input ''i_tx_node'' must be empty or have one entry per Rx terminal.' );                       % C++
assert_throws( @() call( Ls, [ 4, 5 ] ), 'Entry 2: Input ''i_tx_node'' must be the index of a Tx node.' );                                  % C++, 1-based
assert_throws( @() call( Ls, [ 4, 0 ] ), 'Entries in ''i_tx_node'' cannot be 0 (1-based index).' );

%% flags (input 2): 'oxygen' as get_channels_from_rays with the same flag, 3.5 GHz (no loss) and 60 GHz; off by
% default; omitted, [] or {} = no flag; 'nolinkgain' leaves out the link gain
Lx = setfield( Ls, 'center_freq', [ 3.5e9; 60e9 ] ); %#ok<SFLD>
Lx = quadriga_lib.init_link_states( Lx, '38.901', [], [], [], [], '', 5 );
rays = quadriga_lib.generate_rays( Lx );
ref = @(flags) quadriga_lib.get_channels_from_rays( Lx, rays, flags, [], [ 4; 1 ] );
off = ref( {} );
on = ref( 'oxygen' );
assertEqual( numel( on ), 6 );
call = @(flags) quadriga_lib.get_channels_layout( Lx, flags, [ 4; 1 ] );
assert_same_channels( call( 'oxygen' ), on );
assert_same_channels( call( [] ), off );
assert_same_channels( call( {} ), off );
none = call( 'nolinkgain' );
assert_same_channels( none, ref( 'nolinkgain' ) );
power = @(c) sum( abs( c.coeff(:) ).^2 );
for n = 1 : 6
    assertEqual( power( on(n) ) < 0.99 * power( off(n) ), n > 3 );
end
assertTrue( power( none(1) ) > 1e3 * power( off(1) ) );                         % without the link gain
assert_throws( @() call( true ), 'Input ''flags'' must be a char array, a string or a cell array of strings.' );
assert_throws( @() call( 'y' ), 'Input ''flags'' has the unknown flag ''y''; allowed: ''rays'', ''phase'', ''drift'', ''oxygen'', ''nolinkgain'', ''all''.' );   % C++
assert_throws( @() call( { 'oxygen', 'oxygen' } ), 'Input ''flags'' has the flag ''oxygen'' more than once.' );       % C++

%% Screens: a screen 2 m in front of the UT on the LOS ray of a LOS link lowers the power
fn_tx_l = 'test_get_channels_layout_tx_los.csv';
fn_rx_l = 'test_get_channels_layout_rx_los.csv';
cleanup_l = onCleanup( @() delete_files( { fn_tx_l, fn_rx_l } ) ); %#ok<NASGU>
write_text( fn_tx_l, 'name,x,y,z,scenario\nA,0,0,25,UMa_LOS\n' );
write_text( fn_rx_l, 'name,x,y,z,indoor\nU1,100,0,1.5,0\n' );
Ll = quadriga_lib.layout_csv_read( fn_tx_l, fn_rx_l, '', 3.5e9 );
c0 = quadriga_lib.get_channels_layout( Ll, [], [], [], 0.5, '', 5 );
Ll.screens = struct( 'pos', [ 98; 0; 1.5 ], 'size', [ 1; 4 ] );
c1 = quadriga_lib.get_channels_layout( Ll, [], [], [], 0.5, '', 5 );
assertTrue( power( c1(1) ) < 0.5 * power( c0(1) ) );

%% Outputs: none and fewer
quadriga_lib.get_channels_layout( L2 );
assertTrue( isequaln( ans, ch2 ) );
[ ~, chan_ind2 ] = quadriga_lib.get_channels_layout( L2 );
assertEqual( chan_ind2, uint64( [ 1, 2, 1, 2, 1, 2, 1, 2; 1, 1, 2, 2, 1, 1, 2, 2; 1, 1, 1, 1, 2, 2, 2, 2; 1, 2, 3, 4, 1, 2, 3, 4; 3, 3, 3, 3, 3, 3, 3, 3 ] ) );

%% Type handling: single times as a column, int8 seed
ch = quadriga_lib.get_channels_layout( L, [], [], single( [ 0; 1; 2 ] ), 0.5, '', int8( 5 ) );
assertEqual( size( ch(1).coeff, 4 ), 3 );

%% Errors
assert_throws( @() quadriga_lib.get_channels_layout(  ), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.get_channels_layout( L, [], [], [], 0.5, '', 5, {}, 1 ), 'Wrong number of input arguments.' );
assert_throws( @() out3( L2 ), 'Wrong number of output arguments.' );
assert_throws( @() quadriga_lib.get_channels_layout( 1 ), 'Input ''layout'' must be a 1x1 struct.' );
assert_throws( @() quadriga_lib.get_channels_layout( L, [], [], [], 0.5, '', -2 ), 'Input ''seed'' must be -1 or a non-negative integer.' );
assert_throws( @() quadriga_lib.get_channels_layout( L, [], [], [], 0.5, '', 5, 5 ), 'Input ''config_dirs'' must be a cell array of strings.' );
assert_throws( @() quadriga_lib.get_channels_layout( L2, { 'phase', 'drift' } ), 'Flags ''phase'' and ''drift'' cannot be combined.' );     % C++
assert_throws( @() quadriga_lib.get_channels_layout( L2, [], [], [], 2 ), 'Input ''overlap'' must be in [0, 1].' );         % C++, input 5
assert_throws( @() quadriga_lib.get_channels_layout( L2, [], [], [], 0.5, 'quadriga' ), 'but the links of the layout were drawn for ''38.901''' );   % C++
assert_throws( @() quadriga_lib.get_channels_layout( Lc, [], [], [], 0.5, '', 5 ), 'scenario ''MyUMa'' is neither a scenario family nor a conf file' );   % C++
Lp.pairing = [ 0; 1 ];
assert_throws( @() quadriga_lib.get_channels_layout( Lp ), 'Entries in ''layout.pairing'' cannot be 0 (1-based index).' );

%% A moved installation: the wrapper finds the shipped conf folder next to its own MEX file and uses it before the folder compiled in
root = tempname();
mkdir( fullfile( root, '+quadriga_lib' ) );
cleanup3 = onCleanup( @() remove_install( root ) ); %#ok<NASGU>
for name = { 'get_channels_layout', 'conf_file_list' }
    copyfile( which( [ 'quadriga_lib.', name{1} ] ), fullfile( root, '+quadriga_lib' ) );
end
mkdir( fullfile( root, 'data' ) );
copyfile( fileparts( L2.links.conf_files{2} ), fullfile( root, 'data', 'config' ) );
addpath( root );
chm = quadriga_lib.get_channels_layout( L, [], [], [], 0.5, '', 5 );
assertTrue( isequaln( chm, ch2 ) );
% The shipped folder of the copy is searched first: a changed NLOS conf in it changes the channels
fn_conf = fullfile( root, 'data', 'config', '3GPP_38.901_v19_UMa_NLOS.conf' );
txt = fileread( fn_conf );
txt_new = regexprep( txt, '(?m)^DS_mu\s*=\s*-6\.47', 'DS_mu = -7.0' );
assertFalse( strcmp( txt, txt_new ) );                                          % the edit took effect (else the conf changed)
write_text( fn_conf, strrep( txt_new, '%', '%%' ) );
chn = quadriga_lib.get_channels_layout( L, [], [], [], 0.5, '', 5 );
assertFalse( isequaln( chn, ch2 ) );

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
[~, ~, ~] = quadriga_lib.get_channels_layout( varargin{:} ); %#ok<ASGLU>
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

% Remove a copy of the installation from the path and from the disk
function remove_install(root)
rmpath( root );
state = warning( 'off', 'all' );                                                % a loaded MEX file locks the folder on Windows
try
    rmdir( root, 's' );
catch
end
warning( state );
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
